"""Documentation tests: runnable examples, exact CLI usage text, field coverage and links.

**Runnable examples.** A fenced ``bash`` or ``python`` block in one of ``DOCS``
runs when the line before its opening fence (blank lines aside) is an HTML comment::

    <!-- runnable -->              default suite
    <!-- runnable: gurobi -->      needs a Gurobi license (pytest marker ``gurobi``)
    <!-- runnable: slow -->        long (pytest marker ``slow``)

The markers are pytest markers (``gurobi``, ``slow``). The runnable blocks of one document with
the same markers form one *session* (one test): they run in file order in a fresh workspace, so a
block may use the files that earlier blocks of its session wrote, but never those of another
session. The workspace holds copies of ``configs/examples`` and ``specs``. Bash blocks run with
``bash -euo pipefail``, Python blocks with this interpreter, both in the workspace with
``ATOMLOSS_CACHE_DIR`` inside it, ``MPLBACKEND=Agg`` and single-threaded numerics.
``uv run [--offline] CMD ...`` runs ``CMD`` of this virtual environment (a shim on ``PATH``), so
examples are written as users type them.

**Usage text.** A ``text`` block after ``<!-- usage: atomloss CMD ... -->`` must equal that
command's ``--help`` at 100 columns, and ``docs/cli.md`` must have one for every command and
subcommand. ``ATOMLOSS_UPDATE_DOCS=1 uv run pytest tests/integration/test_docs.py -k usage``
rewrites them.

**Field coverage.** The table after ``<!-- fields: NAME -->`` in ``docs/config-reference.md`` /
``docs/results-format.md`` must list exactly the fields of NAME (first column, in backticks). In
the config tables, a default cell that is a single backticked TOML value must equal the field's
normalized default, and required fields must say ``required``.

**Links.** Relative links of the user docs must point to existing files.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
RELEASE_READMES = (
    ROOT / "patches/pymatching/README.md",
    ROOT / "benchmarks/belief_matching/README.md",
)
DOCS = (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *RELEASE_READMES)
USER_DOCS = (
    tuple(
        ROOT / name
        for name in (
            "README.md",
            "docs/architecture.md",
            "docs/belief-matching.md",
            "docs/cli.md",
            "docs/config-reference.md",
            "docs/results-format.md",
        )
    )
    + RELEASE_READMES
)
CLI_DOC = ROOT / "docs" / "cli.md"
MARKS = ("gurobi", "slow")
LANGUAGES = ("bash", "python")
BLOCK_TIMEOUT = 600.0
HELP_COLUMNS = "100"
UPDATE_ENV = "ATOMLOSS_UPDATE_DOCS"

_FENCE = re.compile(r"^(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})\s*(?P<info>[^`\s]*)[^`]*$")
_COMMENT = re.compile(
    r"^\s*<!--\s*(?P<kind>runnable|usage|fields)\s*(?::\s*(?P<arg>.*?))?\s*-->\s*$"
)


# ---------------------------------------------------------------------------------------------
# Markdown parsing


@dataclass(frozen=True, slots=True)
class Block:
    """A fenced code block with the directive comment before it (if any)."""

    path: Path
    line: int  # 1-based line of the opening fence
    lang: str
    code: str
    directive: str  # "runnable" | "usage" | "fields" | ""
    arg: str
    start: int  # index of the first content line
    end: int  # index of the closing fence line

    @property
    def where(self) -> str:
        return f"{self.path.relative_to(ROOT)}:{self.line}"


def parse_blocks(path: Path) -> list[Block]:
    """Every fenced code block of ``path`` (top-level fences only, no nesting)."""
    lines = path.read_text().splitlines()
    blocks: list[Block] = []
    directive, arg = "", ""
    i = 0
    while i < len(lines):
        line = lines[i]
        comment = _COMMENT.match(line)
        if comment:
            directive, arg = comment.group("kind"), (comment.group("arg") or "").strip()
            i += 1
            continue
        fence = _FENCE.match(line)
        if fence is None:
            if line.strip():
                directive, arg = "", ""
            i += 1
            continue
        marker = fence.group("fence")
        end = i + 1
        while end < len(lines) and not (
            lines[end].strip().startswith(marker[0] * len(marker))
            and not lines[end].strip().strip(marker[0])
        ):
            end += 1
        if end == len(lines):
            raise AssertionError(f"{path}:{i + 1}: unclosed code fence")
        code = "\n".join(lines[i + 1 : end])
        lang = fence.group("info").lower()
        blocks.append(Block(path, i + 1, lang, code, directive, arg, i + 1, end))
        directive, arg = "", ""
        i = end + 1
    return blocks


def directive_blocks(path: Path, kind: str) -> list[Block]:
    return [b for b in parse_blocks(path) if b.directive == kind]


def table_after(path: Path, marker: str) -> list[list[str]]:
    """Body rows (cells) of the first Markdown table after ``<!-- fields: marker -->``."""
    lines = path.read_text().splitlines()
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if (m := _COMMENT.match(line))
            and m.group("kind") == "fields"
            and m.group("arg") == marker
        ),
        None,
    )
    if start is None:
        raise AssertionError(f"{path.name}: no <!-- fields: {marker} --> marker")
    i = start + 1
    while i < len(lines) and not lines[i].lstrip().startswith("|"):
        if lines[i].strip():
            raise AssertionError(
                f"{path.name}: <!-- fields: {marker} --> is not followed by a table"
            )
        i += 1
    rows: list[list[str]] = []
    for line in lines[i + 2 :]:  # skip the header and the |---| row
        if not line.lstrip().startswith("|"):
            break
        rows.append([cell.strip() for cell in _split_row(line)])
    return rows


def _split_row(line: str) -> list[str]:
    """Cells of a table row; ``|`` inside backticks or escaped as ``\\|`` does not split."""
    cells, cell, code = [], [], False
    text = line.strip().strip("|")
    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text) and text[i + 1] == "|":
            cell.append("|")
            i += 2
            continue
        if c == "`":
            code = not code
        if c == "|" and not code:
            cells.append("".join(cell))
            cell = []
        else:
            cell.append(c)
        i += 1
    cells.append("".join(cell))
    return cells


def _code_spans(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


# ---------------------------------------------------------------------------------------------
# Runnable examples


@dataclass(frozen=True, slots=True)
class Session:
    doc: Path
    marks: tuple[str, ...]
    blocks: tuple[Block, ...]

    @property
    def id(self) -> str:
        return f"{self.doc.relative_to(ROOT)}[{'+'.join(self.marks) or 'default'}]"


def _runnable_marks(block: Block) -> tuple[str, ...]:
    marks = tuple(sorted(set(block.arg.replace(",", " ").split())))
    unknown = [m for m in marks if m not in MARKS]
    if unknown:
        raise AssertionError(f"{block.where}: unknown runnable marker(s) {unknown}; use {MARKS}")
    if block.lang not in LANGUAGES:
        raise AssertionError(
            f"{block.where}: runnable blocks must be {LANGUAGES}, got {block.lang!r}"
        )
    return marks


def collect_sessions() -> list[Session]:
    sessions: list[Session] = []
    for doc in DOCS:
        groups: dict[tuple[str, ...], list[Block]] = {}
        for block in directive_blocks(doc, "runnable"):
            groups.setdefault(_runnable_marks(block), []).append(block)
        sessions += [Session(doc, marks, tuple(blocks)) for marks, blocks in groups.items()]
    return sessions


SESSIONS = collect_sessions()

_UV_SHIM = """#!/bin/sh
# Test shim: 'uv run [--offline] [--project DIR] CMD ARGS...' runs CMD of the test's environment.
if [ "$1" != run ]; then echo "uv shim: only 'uv run' works in runnable docs" >&2; exit 2; fi
shift
while [ $# -gt 0 ]; do
  case "$1" in
    --offline|--frozen|--locked|--no-sync|--quiet|-q) shift ;;
    --project|--directory) shift 2 ;;
    --*) echo "uv shim: unsupported option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
exec "$@"
"""


def _copy(rel: str, workspace: Path) -> None:
    src, dst = ROOT / rel, workspace / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.exists():
        shutil.copy2(src, dst)


def make_workspace(tmp: Path) -> tuple[Path, dict[str, str]]:
    """A fresh workspace and the environment of the session's blocks."""
    workspace = tmp / "ws"
    workspace.mkdir()
    for rel in ("configs/examples", "specs"):
        _copy(rel, workspace)
    shim = tmp / "bin"
    shim.mkdir()
    (shim / "uv").write_text(_UV_SHIM)
    (shim / "uv").chmod(0o755)
    env = dict(os.environ)
    env.update(
        PATH=os.pathsep.join([str(shim), str(Path(sys.executable).parent), env.get("PATH", "")]),
        ATOMLOSS_CACHE_DIR=str(tmp / "cache"),
        MPLBACKEND="Agg",
        COLUMNS=HELP_COLUMNS,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        GRB_THREADS="1",
    )
    env.pop("VIRTUAL_ENV", None)
    return workspace, env


def run_block(block: Block, index: int, workspace: Path, env: Mapping[str, str]) -> None:
    script_dir = workspace.parent / "blocks"
    script_dir.mkdir(exist_ok=True)
    if block.lang == "bash":
        script = script_dir / f"{index:02d}_line{block.line}.sh"
        script.write_text(block.code + "\n")
        cmd = ["bash", "-euo", "pipefail", str(script)]
    else:
        script = script_dir / f"{index:02d}_line{block.line}.py"
        script.write_text(block.code + "\n")
        cmd = [sys.executable, str(script)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=workspace,
            env=dict(env),
            capture_output=True,
            text=True,
            timeout=BLOCK_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"{block.where}: {block.lang} block timed out after {exc.timeout} s")
    if proc.returncode != 0:
        pytest.fail(
            f"{block.where}: {block.lang} block failed with exit code {proc.returncode}\n"
            f"--- block ---\n{block.code}\n--- stdout (tail) ---\n{_tail(proc.stdout)}\n"
            f"--- stderr (tail) ---\n{_tail(proc.stderr)}",
            pytrace=False,
        )


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-lines:])


@pytest.mark.parametrize(
    "session",
    [pytest.param(s, id=s.id, marks=[getattr(pytest.mark, m) for m in s.marks]) for s in SESSIONS],
)
def test_runnable_examples(
    session: Session, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    if "gurobi" in session.marks:
        request.getfixturevalue("gurobi_env")
    workspace, env = make_workspace(tmp_path)
    if session.doc in (ROOT / "README.md", *RELEASE_READMES, ROOT / "docs/belief-matching.md"):
        for rel in (
            "configs/belief_matching",
            "benchmarks/belief_matching",
            "tools/belief_matching.py",
            "tools/replay_belief_matching.py",
            "tools/sweep_belief_matching.py",
        ):
            _copy(rel, workspace)
    for index, block in enumerate(session.blocks):
        run_block(block, index, workspace, env)


def test_runnable_directives_are_valid() -> None:
    """Every runnable block parses (markers, language) and every user doc has some."""
    docs_with_examples = {s.doc for s in SESSIONS}
    assert set(USER_DOCS) <= docs_with_examples, sorted(
        str(p.relative_to(ROOT)) for p in set(USER_DOCS) - docs_with_examples
    )
    for session in SESSIONS:
        assert session.blocks


# ---------------------------------------------------------------------------------------------
# CLI usage text


def _commands() -> dict[str, argparse.ArgumentParser]:
    from atomloss.cli import build_parser

    out: dict[str, argparse.ArgumentParser] = {}

    def walk(parser: argparse.ArgumentParser, name: str) -> None:
        out[name] = parser
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub_name, sub in action.choices.items():
                    walk(sub, f"{name} {sub_name}")

    walk(build_parser(), "atomloss")
    return out


def _help(parser: argparse.ArgumentParser) -> str:
    return parser.format_help().rstrip("\n")


def test_cli_usage_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", HELP_COLUMNS)
    commands = _commands()
    blocks = directive_blocks(CLI_DOC, "usage")
    documented = [b.arg for b in blocks]
    duplicates = sorted({c for c in documented if documented.count(c) > 1})
    assert not duplicates, f"docs/cli.md: usage blocks documented twice: {duplicates}"
    unknown = sorted(set(documented) - set(commands))
    assert not unknown, f"docs/cli.md: usage blocks of unknown commands: {unknown}"
    missing = [c for c in commands if c not in documented]

    stale = [b for b in blocks if b.code.rstrip("\n") != _help(commands[b.arg])]
    if os.environ.get(UPDATE_ENV) and stale:
        lines = CLI_DOC.read_text().splitlines()
        for b in sorted(stale, key=lambda b: b.start, reverse=True):
            lines[b.start : b.end] = _help(commands[b.arg]).splitlines()
        CLI_DOC.write_text("\n".join(lines) + "\n")
        stale = []
    assert not missing, f"docs/cli.md: no <!-- usage: ... --> block for {missing}"
    assert not stale, (
        f"docs/cli.md: usage text out of date for {[b.arg for b in stale]}; regenerate with "
        f"{UPDATE_ENV}=1 uv run pytest tests/integration/test_docs.py -k usage"
    )


# ---------------------------------------------------------------------------------------------
# Field coverage


def _toml_value(text: str) -> Any:
    return tomllib.loads(f"v = {text}")["v"]


def _check_table(
    doc: Path,
    marker: str,
    fields: Mapping[str, Any],
    *,
    default_column: int | None = None,
    required: frozenset[str] = frozenset(),
) -> None:
    """Rows of the marked table name exactly ``fields`` ({name: normalized default}); a backticked
    TOML value in the default column must equal the default, ``required`` must say so."""
    rows = table_after(doc, marker)
    names: list[str] = []
    for row in rows:
        spans = _code_spans(row[0])
        assert spans, f"{doc.name} [{marker}]: first cell without a `name`: {row[0]!r}"
        name = spans[0]
        names.append(name)
        if default_column is None or name not in fields:
            continue
        cell = row[default_column]
        if name in required:
            assert cell.lower().startswith("required"), f"{doc.name} [{marker}] {name}: required"
            continue
        assert not cell.lower().startswith("required"), (
            f"{doc.name} [{marker}] {name}: has a default"
        )
        values = _code_spans(cell)
        if len(values) == 1 and cell == f"`{values[0]}`":  # a bare value; prose is not checked
            documented = _toml_value(values[0])
            assert documented == fields[name], (
                f"{doc.name} [{marker}] {name}: documented default {values[0]} != {fields[name]!r}"
            )
    assert len(names) == len(set(names)), f"{doc.name} [{marker}]: duplicate rows"
    assert set(names) == set(fields), (
        f"{doc.name} [{marker}]: missing {sorted(set(fields) - set(names))}, "
        f"unknown {sorted(set(names) - set(fields))}"
    )


def _dataclass_fields(
    cls: type, skip: frozenset[str] = frozenset()
) -> tuple[dict[str, Any], frozenset[str]]:
    from atomloss.config.schema import dump_value, field_default

    defaults: dict[str, Any] = {}
    required: set[str] = set()
    for f in dataclasses.fields(cls):
        if f.name in skip or not f.init:
            continue
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            required.add(f.name)
            defaults[f.name] = None
        else:
            defaults[f.name] = dump_value(
                field_default(cls, f.name), f.metadata.get("key_prefix", "")
            )
    return defaults, frozenset(required)


def _config_tables() -> Iterator[tuple[str, type, frozenset[str]]]:
    from atomloss.circuits.spec import NoiseRates
    from atomloss.config import decoders as dec, schema

    base = frozenset(f.name for f in dataclasses.fields(dec.DecoderBase))
    milp = frozenset(f.name for f in dataclasses.fields(dec.MilpParams))
    yield "meta", schema.Meta, frozenset()
    yield "code", schema.CodeSpec, frozenset()
    yield "noise", NoiseRates, frozenset()
    yield "sweep", schema.SweepSpec, frozenset()
    yield "sampling", schema.SamplingSpec, frozenset()
    yield "sampling.patterns", schema.PatternSpec, frozenset()
    yield "stopping", schema.StoppingSpec, frozenset()
    yield "ablation", schema.AblationSpec, frozenset()
    yield "runtime", schema.RuntimeSpec, frozenset()
    yield "decoder", dec.DecoderBase, frozenset()
    yield "milp", dec.MilpParams, frozenset()
    for cls in dec.DECODER_CONFIGS.values():
        own = frozenset(f.name for f in dataclasses.fields(cls)) - base - milp
        if own:
            yield cls().type.value, cls, base | milp


def test_config_reference_lists_every_field() -> None:
    from atomloss.config import spec
    from atomloss.config.loader import TOP_LEVEL_KEYS

    doc = ROOT / "docs" / "config-reference.md"
    for marker, cls, skip in _config_tables():
        fields, required = _dataclass_fields(cls, skip)
        _check_table(doc, marker, fields, default_column=2, required=required)
    for marker, keys in (
        ("config", TOP_LEVEL_KEYS),
        ("spec", spec.SPEC_KEYS),
        ("spec.lookup", spec.LOOKUP_KEYS),
        ("spec.grid", spec.GRID_KEYS),
        ("spec.pauli_loss_mix", spec.MIX_KEYS),
    ):
        _check_table(doc, marker, dict.fromkeys(keys))


def test_results_format_lists_every_field() -> None:
    from atomloss.circuits import build_circuit
    from atomloss.config import load_config
    from atomloss.results import DecoderStats, PairStats, PointResult, ResultFile, provenance
    from atomloss.sim.engine import circuit_stats

    doc = ROOT / "docs" / "results-format.md"
    cfg = load_config(ROOT / "configs" / "examples" / "quick.toml")
    point = cfg.points()[0]
    tables: dict[str, Iterable[str]] = {
        "result": ResultFile(config={}, config_hash="", physics_hash="", rng_layout=1).to_dict(),
        "point": PointResult(d=3, p=0.01, p_index=0, rounds=9).to_dict(),
        "decoder_stats": DecoderStats().to_dict(),
        "pair_stats": PairStats().to_dict(),
        # A run's provenance: collect() plus the engine's additions.
        "provenance": [*provenance.collect(workers=1, command="atomloss"), "config_path", "engine"],
        "circuit": circuit_stats(build_circuit(cfg.circuit_spec(), point.d, point.noise)),
    }
    for marker, keys in tables.items():
        _check_table(doc, marker, dict.fromkeys(keys))


# ---------------------------------------------------------------------------------------------
# Links

_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


@pytest.mark.parametrize("doc", USER_DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(doc: Path) -> None:
    text = doc.read_text()
    code_free = re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    broken = []
    for target in _LINK.findall(code_free):
        if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue
        path = target.split("#", 1)[0]
        if not (doc.parent / path).exists():
            broken.append(target)
    assert not broken, f"{doc.relative_to(ROOT)}: broken links {broken}"
