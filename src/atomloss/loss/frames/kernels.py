"""numba kernels: op codes, RNG, packed bit rows, loss patterns, masked frames, port model.

**Bit rows.** Every per-shot or per-pattern quantity is a row of uint64 words over the shot (or
pattern) axis: shot ``s`` is bit ``s % 64`` of word ``s // 64``. On a little-endian machine the
bytes of such a row are exactly ``ShotBatch``'s little-endian uint8 packing. Bits past the end of
a row are kept 0 by every kernel that writes outputs.

**RNG.** xoshiro256** with a uint64[4] state that the kernels advance in place. States come from
``rng_state(seed, *key)``: numpy's ``SeedSequence(seed, spawn_key=key)``, so every (seed, key)
names an independent stream and a batch depends only on its arguments. Bernoulli(p) streams are
sampled by geometric skipping (``geom_skip``): the gap to the next success is
``floor(log(u) / log(1 - p))``, so a stream costs one draw per success (plus one).

**Masked frames.** ``masked_frames`` runs the Pauli frames of all shots of a tile through the op
program at once, 64 shots per word. A gate acts on the shots where its slot's dropped bit is 0
(``~dropped & ...``); a lost measurement gets random X and Z flips first. Resets and
measurements re-randomize the frame component that is a stabilizer of the new state (stabilizer
randomization), which is what makes the frames of a gate-deleted circuit sample its outcomes. All
of this is linear, so it is exact for any gate set the compiler accepts (see ``compile``).

**Port model.** ``propagate_sources`` (precompute), ``port_tile`` (sampling), ``port_eval`` and
``port_signatures`` (one shot, for ``validation``); the method is described in ``ports``.

**Disk cache.** The kernels are compiled on first use and cached on disk (``cache=True``). numba
checks a cached kernel only against the file that defines it, while the compiled code keeps the
constants it read and the code of the kernels it calls as they were. So every cached kernel, and
every constant and helper one reads, lives in this module: an edit here invalidates them all.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Op codes of ``FrameProgram`` (see ``compile``). Gates: op_arg = slot (-1: never dropped).
# Measurements: op_arg = measurement id. Noise: op_arg = site; OP_FLIP flips the record of
# measurement op_b.
OP_CX, OP_CZ, OP_SWAP, OP_H, OP_S = 0, 1, 2, 3, 4  # OP_H: x <-> z; OP_S: z ^= x
OP_R, OP_RX = 5, 6
OP_M, OP_MX, OP_MR = 7, 8, 9
OP_NOISE1, OP_NOISE2, OP_FLIP = 10, 11, 12
LAST_GATE = OP_S  # op codes <= LAST_GATE are gates

ZERO = np.uint64(0)
ONE = np.uint64(1)
NEVER = 4_000_000_000_000_000_000  # geometric gap of a probability-0 stream


def rng_state(seed: int, *key: int) -> np.ndarray:
    """uint64 [4] xoshiro256** state of stream ``key`` of ``seed``."""
    state = np.random.SeedSequence(seed, spawn_key=key).generate_state(4, np.uint64)
    if not state.any():  # the all-zero state is a fixed point of xoshiro
        state[0] = 1
    return state


def log_q(p: np.ndarray | float) -> np.ndarray:
    """log(1 - p) (float64; -inf for p >= 1), the parameter of ``geom_skip``."""
    with np.errstate(divide="ignore"):
        return np.log1p(-np.minimum(np.asarray(p, dtype=np.float64), 1.0))


def words(bits: int) -> int:
    return (bits + 63) // 64


# ------------------------------------------------------------------------------------------------
# RNG
# ------------------------------------------------------------------------------------------------


@njit(inline="always")
def _rotl(x, k):
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit(inline="always")
def next_u64(s):
    s0, s1, s2, s3 = s[0], s[1], s[2], s[3]
    result = _rotl(s1 * np.uint64(5), 7) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = _rotl(s3, 45)
    s[0], s[1], s[2], s[3] = s0, s1, s2, s3
    return result


@njit(inline="always")
def next_f64(s):
    """Uniform in [0, 1) with 53 random bits."""
    return np.float64(next_u64(s) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(inline="always")
def geom_skip(s, logq):
    """Failures before the next success of a Bernoulli(p) stream, ``logq = log(1 - p)``."""
    if logq == 0.0:  # p == 0
        return NEVER
    if logq == -np.inf:  # p == 1
        return 0
    v = np.log(1.0 - next_f64(s)) / logq  # 1 - u in (0, 1]
    if v > 4e18:
        return NEVER
    return np.int64(v)


@njit(inline="always")
def pick_component(s, comp_cum, lo, hi, uniform):
    """Component of a fired site: the first j in [lo, hi) with u < comp_cum[j], or for a site
    whose components are equally likely (``uniform``) directly lo + floor(u (hi - lo))."""
    u = next_f64(s)
    if uniform:
        return min(lo + np.int64(u * (hi - lo)), hi - 1)
    j = lo
    while j < hi - 1 and comp_cum[j] <= u:
        j += 1
    return j


# ------------------------------------------------------------------------------------------------
# Packed bit rows
# ------------------------------------------------------------------------------------------------


@njit(inline="always")
def _ctz(v):
    """Index of the lowest set bit of a non-zero uint64."""
    n = 0
    if (v & np.uint64(0xFFFFFFFF)) == 0:
        n += 32
        v >>= np.uint64(32)
    if (v & np.uint64(0xFFFF)) == 0:
        n += 16
        v >>= np.uint64(16)
    if (v & np.uint64(0xFF)) == 0:
        n += 8
        v >>= np.uint64(8)
    if (v & np.uint64(0xF)) == 0:
        n += 4
        v >>= np.uint64(4)
    if (v & np.uint64(0x3)) == 0:
        n += 2
        v >>= np.uint64(2)
    if (v & ONE) == 0:
        n += 1
    return n


@njit(inline="always")
def _get64(row, bit):
    """The 64 bits of ``row`` from bit ``bit`` on (bits past the end read as 0)."""
    w = bit >> 6
    sh = bit & 63
    v = row[w] >> np.uint64(sh)
    if sh and w + 1 < row.shape[0]:
        v |= row[w + 1] << np.uint64(64 - sh)
    return v


@njit(inline="always")
def _or64(row, bit, v):
    """OR the 64 bits ``v`` into ``row`` from bit ``bit`` on (bits past the end must be 0)."""
    w = bit >> 6
    sh = bit & 63
    row[w] |= v << np.uint64(sh)
    if sh and w + 1 < row.shape[0]:
        row[w + 1] |= v >> np.uint64(64 - sh)


@njit(inline="always")
def blit_row(dst, dst_bit, src, src_bit, nbits):
    """OR bits ``src[src_bit : src_bit + nbits]`` into ``dst`` from ``dst_bit`` on.

    Only source bits inside the range are read, so ``src`` may be ``dst`` itself when the
    destination range starts at or after the end of the source range.
    """
    if src_bit & 63 == 0:  # word-aligned source (the common case): one shift per word
        w0 = src_bit >> 6
        d0 = dst_bit >> 6
        sh = dst_bit & 63
        full = nbits >> 6
        for k in range(full):
            v = src[w0 + k]
            dst[d0 + k] |= v << np.uint64(sh)
            if sh:
                dst[d0 + k + 1] |= v >> np.uint64(64 - sh)
        rest = nbits & 63
        if rest:
            v = src[w0 + full] & ((ONE << np.uint64(rest)) - ONE)
            _or64(dst, dst_bit + 64 * full, v)
        return
    k = 0
    while k < nbits:
        v = _get64(src, src_bit + k)
        if nbits - k < 64:
            v &= (ONE << np.uint64(nbits - k)) - ONE
        if v:
            _or64(dst, dst_bit + k, v)
        k += 64


@njit(cache=True)
def replicate(rows, n, reps):
    """uint64 [R, words(n * reps)]: bits [j n, (j + 1) n) of every row equal bits [0, n) of
    ``rows`` (uint64 [R, >= words(n)], bits past n zero) for each j < reps."""
    total = n * reps
    out = np.zeros((rows.shape[0], (total + 63) >> 6), np.uint64)
    nw = (n + 63) >> 6
    for r in range(rows.shape[0]):
        src = rows[r]
        empty = True
        for w in range(nw):
            if src[w] != 0:
                empty = False
                break
        if empty:
            continue
        dst = out[r]
        blit_row(dst, 0, src, 0, n)
        filled = n
        while filled < total:  # doubling: copies O(total) bits in all
            take = min(filled, total - filled)
            blit_row(dst, filled, dst, 0, take)
            filled += take
    return out


@njit(cache=True)
def scatter(dst, src, n, first, count, rep0, reps):
    """OR a tile into replica-major rows: tile bit ``j * count + i`` (pattern ``first + i`` of
    replica ``rep0 + j``) goes to bit ``(rep0 + j) * n + first + i`` of ``dst``."""
    for r in range(src.shape[0]):
        if count == n:  # whole replicas: one contiguous range
            blit_row(dst[r], rep0 * n, src[r], 0, reps * n)
        else:
            for j in range(reps):
                blit_row(dst[r], (rep0 + j) * n + first, src[r], j * count, count)


@njit(cache=True)
def flip_bits(rows, logq, nbits, s):
    """XOR independent Bernoulli flips (``logq = log(1 - p)``) into bits [0, nbits) of every row."""
    total = rows.shape[0] * nbits
    pos = geom_skip(s, logq)
    while pos < total:
        r = pos // nbits
        b = pos - r * nbits
        rows[r, b >> 6] ^= ONE << np.uint64(b & 63)
        pos += 1 + geom_skip(s, logq)


@njit(inline="always")
def _transpose64(a):
    """In place: bit j of a[i] <-> bit i of a[j] (uint64 [64], bit 0 = least significant)."""
    j = 32
    mask = np.uint64(0x00000000FFFFFFFF)
    while j != 0:
        k = 0
        while k < 64:
            t = ((a[k] >> np.uint64(j)) ^ a[k + j]) & mask
            a[k + j] ^= t
            a[k] ^= t << np.uint64(j)
            k = (k + j + 1) & ~j
        j >>= 1
        mask ^= mask << np.uint64(j)


@njit(cache=True)
def transpose_bits(acc, num_rows):
    """Shot-major bits uint64 [S, words(num_rows)] (bit r of row s) -> bit rows uint64
    [num_rows, words(S)] (bit s of row r), by 64 x 64 block transposes."""
    shots, nw = acc.shape
    out = np.zeros((num_rows, (shots + 63) >> 6), np.uint64)
    buf = np.empty(64, np.uint64)
    for sb in range(0, shots, 64):
        for rb in range(nw):
            for t in range(64):
                buf[t] = acc[sb + t, rb] if sb + t < shots else ZERO
            _transpose64(buf)
            for t in range(min(64, num_rows - 64 * rb)):
                out[64 * rb + t, sb >> 6] = buf[t]
    return out


# ------------------------------------------------------------------------------------------------
# Loss patterns
# ------------------------------------------------------------------------------------------------


@njit(cache=True)
def draw_events(loss_logq, n, expected, s):
    """Bernoulli(p_e) loss events of ``n`` patterns as CSR event -> patterns: (indptr int64
    [L + 1], pattern ids int32, ascending per event). ``expected`` sizes the first buffer."""
    num_loss = loss_logq.shape[0]
    ptr = np.zeros(num_loss + 1, np.int64)
    cap = max(64, expected)
    pat = np.empty(cap, np.int32)
    k = 0
    for e in range(num_loss):
        logq = loss_logq[e]
        pos = geom_skip(s, logq)
        while pos < n:
            if k == cap:
                cap *= 2
                grown = np.empty(cap, np.int32)
                grown[:k] = pat[:k]
                pat = grown
            pat[k] = pos
            k += 1
            pos += 1 + geom_skip(s, logq)
        ptr[e + 1] = k
    return ptr, pat[:k]


@njit(cache=True)
def pack_events(ev_ptr, ev_pat, first, rows):
    """OR the events into packed pattern rows: bit ``first + i`` of row e for pattern i."""
    for e in range(ev_ptr.shape[0] - 1):
        for k in range(ev_ptr[e], ev_ptr[e + 1]):
            b = first + ev_pat[k]
            rows[e, b >> 6] |= ONE << np.uint64(b & 63)


@njit(cache=True)
def expand_events(
    ev_ptr, ev_pat, cursor, lo, hi, slot_ptr, slot_idx, meas_ptr, meas_idx, num_slots, num_meas
):
    """Dropped slots uint64 [num_slots + 1, words(hi - lo)] (the last row stays 0, for gates that
    are never dropped) and lost measurements uint64 [num_meas, words(hi - lo)] of the patterns
    [lo, hi) (bit i = pattern lo + i).

    ``cursor`` (int64 [L], initially ``ev_ptr[:-1]``) is the first unread entry of each event and
    is advanced past ``hi``: successive calls must cover increasing pattern ranges.
    """
    nw = (hi - lo + 63) >> 6
    dropped = np.zeros((num_slots + 1, nw), np.uint64)
    lost = np.zeros((num_meas, nw), np.uint64)
    for e in range(ev_ptr.shape[0] - 1):
        k = cursor[e]
        end = ev_ptr[e + 1]
        while k < end and ev_pat[k] < hi:
            b = ev_pat[k] - lo
            w = b >> 6
            bit = ONE << np.uint64(b & 63)
            for t in range(slot_ptr[e], slot_ptr[e + 1]):
                dropped[slot_idx[t], w] |= bit
            for t in range(meas_ptr[e], meas_ptr[e + 1]):
                lost[meas_idx[t], w] |= bit
            k += 1
        cursor[e] = k
    return dropped, lost


@njit(cache=True)
def events_by_pattern(ev_ptr, ev_pat, n):
    """Transpose of the event CSR: (indptr int64 [n + 1], loss ids int32 ascending per pattern)."""
    ptr = np.zeros(n + 1, np.int64)
    for k in range(ev_pat.shape[0]):
        ptr[ev_pat[k] + 1] += 1
    for i in range(n):
        ptr[i + 1] += ptr[i]
    idx = np.empty(ptr[n], np.int32)
    fill = ptr[:-1].copy()
    for e in range(ev_ptr.shape[0] - 1):
        for k in range(ev_ptr[e], ev_ptr[e + 1]):
            i = ev_pat[k]
            idx[fill[i]] = e
            fill[i] += 1
    return ptr, idx


# ------------------------------------------------------------------------------------------------
# Masked Pauli frames
# ------------------------------------------------------------------------------------------------


@njit(cache=True)
def masked_frames(
    op_code,
    op_a,
    op_b,
    op_row,
    site_logq,
    site_ptr,
    site_uniform,
    comp_cum,
    comp_pauli,
    dropped,
    lost,
    num_qubits,
    num_meas,
    shots,
    s,
):
    """Measurement flips uint64 [num_meas, words(shots)] of one tile.

    ``op_row`` is ``op_arg`` with the gate slots mapped to rows of ``dropped`` (uint64
    [num_slots + 1, W], last row 0); ``lost`` is uint64 [num_meas, W]. Bits past ``shots`` are
    garbage.
    """
    nw = (shots + 63) >> 6
    x = np.zeros((num_qubits, nw), np.uint64)
    z = np.empty((num_qubits, nw), np.uint64)
    for q in range(num_qubits):
        for w in range(nw):
            z[q, w] = next_u64(s)
    rec = np.zeros((num_meas, nw), np.uint64)
    for o in range(op_code.shape[0]):
        c = op_code[o]
        a = op_a[o]
        b = op_b[o]
        i = op_row[o]
        if c == OP_CX:
            for w in range(nw):
                keep = ~dropped[i, w]
                x[b, w] ^= x[a, w] & keep
                z[a, w] ^= z[b, w] & keep
        elif c == OP_CZ:
            for w in range(nw):
                keep = ~dropped[i, w]
                za = x[b, w] & keep
                zb = x[a, w] & keep
                z[a, w] ^= za
                z[b, w] ^= zb
        elif c == OP_SWAP:
            for w in range(nw):
                keep = ~dropped[i, w]
                dx = (x[a, w] ^ x[b, w]) & keep
                dz = (z[a, w] ^ z[b, w]) & keep
                x[a, w] ^= dx
                x[b, w] ^= dx
                z[a, w] ^= dz
                z[b, w] ^= dz
        elif c == OP_H:
            for w in range(nw):
                d = (x[a, w] ^ z[a, w]) & ~dropped[i, w]
                x[a, w] ^= d
                z[a, w] ^= d
        elif c == OP_S:
            for w in range(nw):
                z[a, w] ^= x[a, w] & ~dropped[i, w]
        elif c == OP_R:
            for w in range(nw):
                x[a, w] = 0
                z[a, w] = next_u64(s)
        elif c == OP_RX:
            for w in range(nw):
                z[a, w] = 0
                x[a, w] = next_u64(s)
        elif OP_M <= c <= OP_MR:  # M, MX, MR
            for w in range(nw):
                lm = lost[i, w]
                if lm != 0:  # lost atom: X_ERROR(0.5) and Z_ERROR(0.5) before the readout
                    x[a, w] ^= next_u64(s) & lm
                    z[a, w] ^= next_u64(s) & lm
                if c == OP_MX:
                    rec[i, w] = z[a, w]
                    x[a, w] = next_u64(s)
                else:
                    rec[i, w] = x[a, w]
                    if c == OP_MR:
                        x[a, w] = 0
                    z[a, w] = next_u64(s)
        elif OP_NOISE1 <= c <= OP_FLIP:  # noise site
            logq = site_logq[i]
            lo = site_ptr[i]
            hi = site_ptr[i + 1]
            pos = geom_skip(s, logq)
            while pos < shots:
                w = pos >> 6
                bit = ONE << np.uint64(pos & 63)
                if c == OP_FLIP:
                    rec[b, w] ^= bit
                else:  # branch-free: the component's flips are unpredictable
                    j = pick_component(s, comp_cum, lo, hi, site_uniform[i])
                    x[a, w] ^= bit & (ZERO - np.uint64(comp_pauli[j, 0]))
                    z[a, w] ^= bit & (ZERO - np.uint64(comp_pauli[j, 1]))
                    if c == OP_NOISE2:
                        x[b, w] ^= bit & (ZERO - np.uint64(comp_pauli[j, 2]))
                        z[b, w] ^= bit & (ZERO - np.uint64(comp_pauli[j, 3]))
                pos += 1 + geom_skip(s, logq)
    return rec


@njit(cache=True)
def xor_rows(rec, ptr, idx):
    """uint64 [len(ptr) - 1, W]: row r is the XOR of the rows ``idx[ptr[r]:ptr[r + 1]]``."""
    nw = rec.shape[1]
    n_out = ptr.shape[0] - 1
    out = np.zeros((n_out, nw), np.uint64)
    for r in range(n_out):
        for k in range(ptr[r], ptr[r + 1]):
            src = idx[k]
            for w in range(nw):
                out[r, w] ^= rec[src, w]
    return out


# ------------------------------------------------------------------------------------------------
# Port model: propagation through the ideal circuit
# ------------------------------------------------------------------------------------------------


@njit(inline="always")
def _inject(rows, r, src, c0, ncol):
    col = src - c0
    if 0 <= col < ncol:
        rows[r, col >> 6] ^= ONE << np.uint64(col & 63)


@njit(cache=True)
def propagate_sources(
    op_code,
    op_a,
    op_b,
    op_arg,
    site_ptr,
    comp_pauli,
    op_gauge,
    num_qubits,
    num_meas,
    num_slots,
    base_lost,
    base_gauge,
    base_virtual,
    out_ptr,
    out_idx,
    c0,
    cw,
):
    """Ideal-circuit propagation of sources [c0, c0 + 64 cw): port bits uint64 [2 num_slots, cw]
    and outputs uint64 [num_outputs, cw], bit c of a row = source c0 + c reaches it."""
    ncol = 64 * cw
    x = np.zeros((num_qubits, cw), np.uint64)
    z = np.zeros((num_qubits, cw), np.uint64)
    rec = np.zeros((num_meas, cw), np.uint64)
    port = np.zeros((2 * num_slots, cw), np.uint64)
    for q in range(num_qubits):
        _inject(z, q, base_gauge + q, c0, ncol)
    for o in range(op_code.shape[0]):
        c = op_code[o]
        a = op_a[o]
        b = op_b[o]
        i = op_arg[o]
        v = base_virtual + 2 * i  # first virtual source of slot i (when i >= 0)
        if c == OP_CX:
            for w in range(cw):
                if i >= 0:
                    port[2 * i, w] = x[a, w]
                    port[2 * i + 1, w] = z[b, w]
                x[b, w] ^= x[a, w]
                z[a, w] ^= z[b, w]
            if i >= 0:
                _inject(x, b, v, c0, ncol)
                _inject(z, a, v + 1, c0, ncol)
        elif c == OP_CZ:
            for w in range(cw):
                if i >= 0:
                    port[2 * i, w] = x[a, w]
                    port[2 * i + 1, w] = x[b, w]
                za = x[b, w]
                zb = x[a, w]
                z[a, w] ^= za
                z[b, w] ^= zb
            if i >= 0:
                _inject(z, b, v, c0, ncol)
                _inject(z, a, v + 1, c0, ncol)
        elif c == OP_SWAP:
            for w in range(cw):
                dx = x[a, w] ^ x[b, w]
                dz = z[a, w] ^ z[b, w]
                if i >= 0:
                    port[2 * i, w] = dx
                    port[2 * i + 1, w] = dz
                x[a, w] ^= dx
                x[b, w] ^= dx
                z[a, w] ^= dz
                z[b, w] ^= dz
            if i >= 0:
                _inject(x, a, v, c0, ncol)
                _inject(x, b, v, c0, ncol)
                _inject(z, a, v + 1, c0, ncol)
                _inject(z, b, v + 1, c0, ncol)
        elif c == OP_H:
            for w in range(cw):
                d = x[a, w] ^ z[a, w]
                if i >= 0:
                    port[2 * i, w] = d
                x[a, w] ^= d
                z[a, w] ^= d
            if i >= 0:
                _inject(x, a, v, c0, ncol)
                _inject(z, a, v, c0, ncol)
        elif c == OP_S:
            for w in range(cw):
                if i >= 0:
                    port[2 * i, w] = x[a, w]
                z[a, w] ^= x[a, w]
            if i >= 0:
                _inject(z, a, v, c0, ncol)
        elif OP_R <= c <= OP_RX:
            for w in range(cw):
                x[a, w] = 0
                z[a, w] = 0
            _inject(z if c == OP_R else x, a, op_gauge[o], c0, ncol)
        elif OP_M <= c <= OP_MR:
            _inject(x, a, base_lost + 2 * i, c0, ncol)
            _inject(z, a, base_lost + 2 * i + 1, c0, ncol)
            if c == OP_MX:
                for w in range(cw):
                    rec[i, w] = z[a, w]
                    x[a, w] = 0
                _inject(x, a, op_gauge[o], c0, ncol)
            else:
                for w in range(cw):
                    rec[i, w] = x[a, w]
                    if c == OP_MR:
                        x[a, w] = 0
                    z[a, w] = 0
                _inject(z, a, op_gauge[o], c0, ncol)
        elif OP_NOISE1 <= c <= OP_NOISE2:
            for j in range(site_ptr[i], site_ptr[i + 1]):
                if comp_pauli[j, 0]:
                    _inject(x, a, j, c0, ncol)
                if comp_pauli[j, 1]:
                    _inject(z, a, j, c0, ncol)
                if c == OP_NOISE2:
                    if comp_pauli[j, 2]:
                        _inject(x, b, j, c0, ncol)
                    if comp_pauli[j, 3]:
                        _inject(z, b, j, c0, ncol)
        elif c == OP_FLIP:
            _inject(rec, b, site_ptr[i], c0, ncol)
    return port, xor_rows(rec, out_ptr, out_idx)


@njit(cache=True)
def set_bits(rows, c0, num_sources):
    """(row int32, source int32) of every set bit of ``rows`` (bit c = source c0 + c), skipping
    sources >= num_sources; ordered by row, then source."""
    count = 0
    for r in range(rows.shape[0]):
        for w in range(rows.shape[1]):
            v = rows[r, w]
            while v != 0:
                v &= v - ONE
                count += 1
    row_of = np.empty(count, np.int32)
    src_of = np.empty(count, np.int32)
    k = 0
    for r in range(rows.shape[0]):
        for w in range(rows.shape[1]):
            v = rows[r, w]
            while v != 0:
                src = c0 + 64 * w + _ctz(v)
                v &= v - ONE
                if src < num_sources:
                    row_of[k] = r
                    src_of[k] = src
                    k += 1
    return row_of[:k], src_of[:k]


@njit(cache=True)
def csr_from_pairs(keys, vals, num_keys):
    """(indptr int64 [num_keys + 1], vals int32 grouped by key, input order kept per key)."""
    ptr = np.zeros(num_keys + 1, np.int64)
    for k in keys:
        ptr[k + 1] += 1
    for i in range(num_keys):
        ptr[i + 1] += ptr[i]
    out = np.empty(keys.shape[0], np.int32)
    fill = ptr[:-1].copy()
    for t in range(keys.shape[0]):
        out[fill[keys[t]]] = vals[t]
        fill[keys[t]] += 1
    return ptr, out


# ------------------------------------------------------------------------------------------------
# Port model: per-shot evaluation
# ------------------------------------------------------------------------------------------------
# ``maps`` is the tuple (response.indptr, response.indices, to_ports.indptr, to_ports.indices,
# port_gauge.indptr, port_gauge.indices) of a PortModel (``PortModel.maps``). ``ports`` is the
# tuple (slot_stamp, port_val, tag, limit) of the current pattern: slot g is active when
# slot_stamp[g] == tag, port_val holds the port bits, and limit = 2 * (last active slot) + 1 is the
# last port bit worth visiting (-1: none active). Rows of to_ports are ascending (time order), so
# a scan stops at the limit. A shot's outputs are one bit row ``row`` (bit r = output r).


@njit(inline="always")
def _apply(src, row, maps, ports):
    """Source ``src`` fires: XOR its outputs into ``row`` and flip the port bits of the active
    slots it reaches."""
    resp_ptr, resp_idx, port_ptr, port_idx = maps[0], maps[1], maps[2], maps[3]
    slot_stamp, port_val, tag, limit = ports[0], ports[1], ports[2], ports[3]
    for k in range(resp_ptr[src], resp_ptr[src + 1]):
        r = resp_idx[k]
        row[r >> 6] ^= ONE << np.uint64(r & 63)
    if limit < 0:  # nothing dropped: skip the (cache-missing) port row
        return
    for k in range(port_ptr[src], port_ptr[src + 1]):
        pb = port_idx[k]
        if pb > limit:
            break
        if slot_stamp[pb >> 1] == tag:
            port_val[pb] ^= 1


@njit(inline="always")
def _substitute(order, row, maps, ports, slot_bits, base_virtual):
    """Forward substitution over the active slots ``order`` (ascending = time order): a slot
    whose port bit is 1 fires the matching virtual source."""
    port_val = ports[1]
    for t in range(order.shape[0]):
        g = order[t]
        for k in range(slot_bits[g]):
            if port_val[2 * g + k]:
                _apply(base_virtual + 2 * g + k, row, maps, ports)


@njit(inline="always")
def _gauge_bit(gid, shot, gauge_stamp, gauge_val, s):
    """Gauge bit ``gid`` of shot ``shot``, drawn on first use."""
    if gauge_stamp[gid] != shot:
        gauge_stamp[gid] = shot
        gauge_val[gid] = np.uint8(next_u64(s) & ONE)
    return gauge_val[gid]


@njit(cache=True)
def port_tile(
    lo,
    n,
    reps,
    ev_ptr,
    ev_idx,
    loss_tables,
    slot_bits,
    groups,
    site_ptr,
    site_uniform,
    comp_cum,
    maps,
    bases,
    num_gauge,
    free_gauge,
    num_out,
    num_meas,
    herald_logq,
    s,
):
    """One tile: patterns ``lo .. lo + n`` of the block (their events: CSR ``ev_ptr`` /
    ``ev_idx``) times ``reps`` replicas, tile shot ``j * n + i`` = replica j of pattern lo + i.

    ``loss_tables`` = (loss_slot.indptr, loss_slot.indices, loss_meas.indptr, loss_meas.indices),
    ``groups`` = (indptr, sites, logq) of the noise sites grouped by probability, ``bases`` =
    (base_lost, base_gauge, base_virtual). Returns the outputs uint64 [num_out, words(n reps)],
    the heralds uint64 [num_meas, words(n reps)] and the dropped gates summed over the shots.
    Shots accumulate in shot-major rows (cache-friendly), transposed at the end.
    """
    slot_ptr, slot_idx = loss_tables[0], loss_tables[1]
    meas_ptr, meas_idx = loss_tables[2], loss_tables[3]
    group_ptr, group_site, group_logq = groups[0], groups[1], groups[2]
    gauge_ptr, gauge_idx = maps[4], maps[5]
    base_lost, base_gauge, base_virtual = bases[0], bases[1], bases[2]
    num_slots = slot_bits.shape[0]
    shots = n * reps
    acc = np.zeros((shots, (num_out + 63) >> 6), np.uint64)
    acc_herald = np.zeros((shots, (num_meas + 63) >> 6), np.uint64)
    slot_stamp = np.full(num_slots, -1, np.int32)  # small enough to stay in L1
    meas_stamp = np.full(num_meas, -1, np.int32)
    gauge_stamp = np.full(num_gauge, -1, np.int32)
    gauge_val = np.zeros(num_gauge, np.uint8)
    port_val = np.zeros(2 * num_slots, np.uint8)
    active = np.empty(num_slots, np.int64)
    lost = np.empty(num_meas, np.int64)
    removed = 0
    for i in range(n):
        n_act = 0
        n_lost = 0
        for k in range(ev_ptr[lo + i], ev_ptr[lo + i + 1]):
            e = ev_idx[k]
            for t in range(slot_ptr[e], slot_ptr[e + 1]):
                g = slot_idx[t]
                if slot_stamp[g] != i:
                    slot_stamp[g] = i
                    active[n_act] = g
                    n_act += 1
            for t in range(meas_ptr[e], meas_ptr[e + 1]):
                mm = meas_idx[t]
                if meas_stamp[mm] != i:
                    meas_stamp[mm] = i
                    lost[n_lost] = mm
                    n_lost += 1
        order = np.sort(active[:n_act])
        ports = (slot_stamp, port_val, np.int32(i), 2 * order[-1] + 1 if n_act else -1)
        removed += n_act * reps
        for j in range(reps):
            shot = j * n + i
            row = acc[shot]
            for t in range(n_act):
                port_val[2 * order[t]] = 0
                port_val[2 * order[t] + 1] = 0
            # Heralds: the lost measurements, XOR Bernoulli(herald_flip).
            hrow = acc_herald[shot]
            for t in range(n_lost):
                hrow[lost[t] >> 6] |= ONE << np.uint64(lost[t] & 63)
            if herald_logq < 0.0:
                pos = geom_skip(s, herald_logq)
                while pos < num_meas:
                    hrow[pos >> 6] ^= ONE << np.uint64(pos & 63)
                    pos += 1 + geom_skip(s, herald_logq)
            # 1. Pauli noise, the randomization of lost measurements, free gauge bits.
            for gi in range(group_logq.shape[0]):
                g_lo = group_ptr[gi]
                size = group_ptr[gi + 1] - g_lo
                logq = group_logq[gi]
                pos = geom_skip(s, logq)
                while pos < size:
                    site = group_site[g_lo + pos]
                    c_lo, c_hi = site_ptr[site], site_ptr[site + 1]
                    _apply(
                        pick_component(s, comp_cum, c_lo, c_hi, site_uniform[site]),
                        row,
                        maps,
                        ports,
                    )
                    pos += 1 + geom_skip(s, logq)
            for t in range(n_lost):
                r = next_u64(s)
                if r & ONE:
                    _apply(base_lost + 2 * lost[t], row, maps, ports)
                if r & np.uint64(2):
                    _apply(base_lost + 2 * lost[t] + 1, row, maps, ports)
            for gid in free_gauge:  # outputs that are random without loss
                if _gauge_bit(gid, shot, gauge_stamp, gauge_val, s):
                    _apply(base_gauge + gid, row, maps, ports)
            if n_act == 0:
                continue
            # 2. Gauge part of the active port bits.
            for t in range(n_act):
                g = order[t]
                for k in range(slot_bits[g]):
                    pb = 2 * g + k
                    for u in range(gauge_ptr[pb], gauge_ptr[pb + 1]):
                        port_val[pb] ^= _gauge_bit(gauge_idx[u], shot, gauge_stamp, gauge_val, s)
            # 3. Corrections of the dropped gates, in time order.
            _substitute(order, row, maps, ports, slot_bits, base_virtual)
    return transpose_bits(acc, num_out), transpose_bits(acc_herald, num_meas), removed


@njit(inline="always")
def _ports_of(active, num_slots):
    """``ports`` tuple (see above) with the slots ``active`` (ascending) active."""
    slot_stamp = np.full(num_slots, -1, np.int32)
    slot_stamp[active] = 0
    limit = 2 * active[-1] + 1 if active.shape[0] else -1
    return (slot_stamp, np.zeros(2 * num_slots, np.uint8), np.int32(0), limit)


@njit(cache=True)
def port_eval(active, fired, gauge_val, num_out, slot_bits, maps, bases, free_gauge):
    """Outputs uint8 [num_out] of one shot with the slots ``active`` (ascending) dropped, the
    sources ``fired`` and the gauge bits ``gauge_val`` (uint8 [num_gauge])."""
    gauge_ptr, gauge_idx = maps[4], maps[5]
    row = np.zeros((num_out + 63) >> 6, np.uint64)
    ports = _ports_of(active, slot_bits.shape[0])
    port_val = ports[1]
    for src in fired:
        _apply(src, row, maps, ports)
    for gid in free_gauge:
        if gauge_val[gid]:
            _apply(bases[1] + gid, row, maps, ports)
    for g in active:
        for k in range(slot_bits[g]):
            pb = 2 * g + k
            for u in range(gauge_ptr[pb], gauge_ptr[pb + 1]):
                port_val[pb] ^= gauge_val[gauge_idx[u]]
    _substitute(active, row, maps, ports, slot_bits, bases[2])
    out = np.zeros(num_out, np.uint8)
    for r in range(num_out):
        out[r] = (row[r >> 6] >> np.uint64(r & 63)) & ONE
    return out


@njit(cache=True)
def port_signatures(active, sources, gauges, num_out, slot_bits, maps, bases):
    """Outputs as bit rows uint64 [len(sources) + len(gauges), words(num_out)] with the slots
    ``active`` (ascending) dropped: of each source of ``sources`` alone, then of each gauge bit
    of ``gauges`` alone (set to 1, every other gauge bit 0)."""
    gauge_ptr, gauge_idx = maps[4], maps[5]
    n_src = sources.shape[0]
    out = np.zeros((n_src + gauges.shape[0], (num_out + 63) >> 6), np.uint64)
    ports = _ports_of(active, slot_bits.shape[0])
    port_val = ports[1]
    for r in range(out.shape[0]):
        for g in active:
            port_val[2 * g] = 0
            port_val[2 * g + 1] = 0
        if r < n_src:
            _apply(sources[r], out[r], maps, ports)
        else:
            gid = gauges[r - n_src]
            _apply(bases[1] + gid, out[r], maps, ports)
            for g in active:
                for k in range(slot_bits[g]):
                    pb = 2 * g + k
                    for u in range(gauge_ptr[pb], gauge_ptr[pb + 1]):
                        if gauge_idx[u] == gid:
                            port_val[pb] ^= 1
        _substitute(active, out[r], maps, ports, slot_bits, bases[2])
    return out
