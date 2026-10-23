"""``atomloss run`` end to end: exit codes, SIGKILL / SIGINT and resume (subprocesses with fakes)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest
from fakes import FakePrepared, FakePreparer, config_dict, expected_points, parse_spec
from test_engine import assert_matches_oracle

from atomloss.cli import main
from atomloss.config import ConfigWarning, load_config, save_config
from atomloss.results import ResultFile, ledger_path, replay

FAKES = Path(__file__).with_name("fakes.py")
SPECS = ("naive=matching,q=0.02", "mle=milp,q=0.012,salt=1,sleep=0.001:0.002")


def write_config(tmp_path: Path, **sections) -> Path:
    path = tmp_path / "configs" / "sub" / "t.toml"
    path.parent.mkdir(parents=True)
    save_config(load_config(config_dict(**sections)), path)
    return path


def cli_args(tmp_path: Path, config: Path, *extra: str) -> list[str]:
    return [
        "run",
        str(config),
        "--configs-root",
        str(tmp_path / "configs"),
        "--results-root",
        str(tmp_path / "results"),
        "--log-dir",
        str(tmp_path / "logs"),
        *extra,
    ]


def start(
    tmp_path: Path, config: Path, specs=SPECS, *extra: str, new_session: bool = False
) -> subprocess.Popen[bytes]:
    cmd = [sys.executable, str(FAKES), *specs, "--", *cli_args(tmp_path, config, *extra)]
    return subprocess.Popen(
        cmd,
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=new_session,
    )


def oracle(config: Path, specs=SPECS) -> FakePreparer:
    fakes: dict[str, FakePrepared] = {}
    at = {}
    for spec in specs:
        label, fake, where = parse_spec(spec)
        fakes[label] = fake
        if where is not None:
            at[label] = where
    return FakePreparer(load_config(config), fakes, at)


def wait_for_tasks(ledger: Path, n: int, proc: subprocess.Popen[bytes], timeout: float = 60) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, proc.stderr.read().decode() if proc.stderr else ""
        if ledger.exists():
            count = ledger.read_bytes().count(b'"t":"task"')
            if count >= n:
                return count
        time.sleep(0.02)
    raise AssertionError("the run made no progress")


def processes_with(token: str) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                cmdline = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if token.encode() in cmdline:
                found.append(int(entry.name))
    return found


# slow: real-signal subprocess run (the default suite keeps test_sigint_exits_130_and_resumes,
# and test_engine.py::test_resume_from_any_ledger_prefix covers resume after a kill in-process)
@pytest.mark.slow
def test_sigkill_then_resume_gives_the_uninterrupted_result(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    out = tmp_path / "results" / "sub" / "t.json"
    proc = start(tmp_path, config, SPECS, "--workers", "4")
    before = wait_for_tasks(ledger_path(out), 15, proc)
    proc.kill()
    proc.communicate(timeout=10)
    deadline = time.monotonic() + 10
    while processes_with(str(config)) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert processes_with(str(config)) == []  # the workers died with the scheduler
    total = ledger_path(out).read_bytes().count(b'"t":"task"')
    assert total >= before
    rerun = start(tmp_path, config, SPECS, "--workers", "3")
    _, err = rerun.communicate(timeout=120)
    assert rerun.returncode == 0, err.decode()
    assert b"resumed" in err
    result = ResultFile.load(out)
    assert result.status == "done"
    assert_matches_oracle(result, expected_points(oracle(config)))
    assert result.provenance["workers"] == 3
    assert list((tmp_path / "logs").glob("atomloss-*.log"))


def test_sigint_exits_130_and_resumes(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    out = tmp_path / "results" / "sub" / "t.json"
    proc = start(tmp_path, config, SPECS, "--workers", "4")
    wait_for_tasks(ledger_path(out), 10, proc)
    proc.send_signal(signal.SIGINT)
    _, err = proc.communicate(timeout=90)
    assert proc.returncode == 130, err.decode()
    assert b"interrupted" in err
    records = replay(ledger_path(out))  # valid ledger
    assert records[0]["t"] == "header"
    partial = ResultFile.load(out)
    assert partial.status == "running"
    rerun = start(tmp_path, config, SPECS, "--workers", "4")
    _, err = rerun.communicate(timeout=120)
    assert rerun.returncode == 0, err.decode()
    assert_matches_oracle(ResultFile.load(out), expected_points(oracle(config)))


# slow: real-signal subprocess run (the default suite keeps test_sigint_exits_130_and_resumes,
# and test_engine.py::test_resume_from_any_ledger_prefix covers resume after a kill in-process)
@pytest.mark.slow
def test_terminal_ctrl_c_lets_running_tasks_finish(tmp_path: Path) -> None:
    """A terminal Ctrl-C signals the whole foreground process group, and ``uv run`` forwards it to
    its child once more: the workers must not see it (the fake, like Gurobi, aborts its solve on
    SIGINT), and the duplicate must not count as a second interrupt."""
    config = write_config(tmp_path, sweep={"p": [0.01]}, stopping={"max_shots": 900})
    out = tmp_path / "results" / "sub" / "t.json"
    specs = ("naive=matching,q=0.02", "mle=milp,q=0.012,salt=1,sleep=0.002:0.004,sigint=1")
    proc = start(tmp_path, config, specs, "--workers", "4", new_session=True)
    wait_for_tasks(ledger_path(out), 5, proc)
    os.killpg(proc.pid, signal.SIGINT)  # the terminal
    os.kill(proc.pid, signal.SIGINT)  # uv run
    _, err = proc.communicate(timeout=90)
    text = err.decode()
    assert proc.returncode == 130, text
    assert "died" not in text and "second interrupt" not in text, text
    assert ResultFile.load(out).provenance["engine"]["crashes"] == 0
    rerun = start(tmp_path, config, specs, "--workers", "4")
    _, err = rerun.communicate(timeout=120)
    assert rerun.returncode == 0, err.decode()
    assert_matches_oracle(ResultFile.load(out), expected_points(oracle(config, specs)))


# slow: real-signal subprocess run (the default suite keeps test_sigint_exits_130_and_resumes,
# and test_engine.py::test_resume_from_any_ledger_prefix covers resume after a kill in-process)
@pytest.mark.slow
def test_second_sigint_kills_the_workers(tmp_path: Path) -> None:
    config = write_config(tmp_path, sweep={"p": [0.01]})
    out = tmp_path / "results" / "sub" / "t.json"
    slow = ("naive=matching", "mle=milp,sleep=0.5:0.5")
    proc = start(tmp_path, config, slow, "--workers", "2")
    wait_for_tasks(ledger_path(out), 1, proc)
    proc.send_signal(signal.SIGINT)
    time.sleep(1.0)  # longer than EngineOptions.interrupt_debounce
    t0 = time.monotonic()
    proc.send_signal(signal.SIGINT)
    _, err = proc.communicate(timeout=30)
    assert proc.returncode == 130, err.decode()
    assert time.monotonic() - t0 < 5
    assert replay(ledger_path(out))[0]["t"] == "header"
    assert processes_with(str(config)) == []


def test_crashing_decoder_exits_2(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    specs = ("naive=matching", "mle=milp,crash=raise,at=1")
    proc = start(tmp_path, config, specs, "--workers", "2")
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 2, err.decode()
    result = ResultFile.load(tmp_path / "results" / "sub" / "t.json")
    assert [pt.status for pt in result.points] == ["done", "failed"]
    assert "RuntimeError: fake decoder crashed" in result.points[1].extra["error"]


def test_config_errors_exit_3(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(tmp_path / "missing.toml")]) == 3
    bad = tmp_path / "bad.toml"
    bad.write_text('schema = "atomloss/1"\n[code]\nvariant = "ROTATD"\n')
    assert main(["run", str(bad)]) == 3
    err = capsys.readouterr().err
    assert "missing.toml" in err and "ROTATD" in err
    config = write_config(tmp_path)
    assert main(cli_args(tmp_path, config, "--points", "d=4", "--dry-run")) == 3
    assert main(cli_args(tmp_path, config, "--workers", "zero", "--dry-run")) == 3
    assert main(cli_args(tmp_path, config, "--max-shots", "0", "--dry-run")) == 3


def test_invalid_toml_names_the_file_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[code\n")
    assert main(["run", str(bad)]) == 3
    err = capsys.readouterr().err
    assert "invalid TOML" in err and err.count("bad.toml") == 1, err


def test_ledger_mismatch_exits_3_unless_forced(tmp_path: Path) -> None:
    config = write_config(tmp_path, sweep={"p": [0.01]})
    fast = ("naive=matching", "mle=milp")
    proc = start(tmp_path, config, fast, "--workers", "2")
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err.decode()
    save_config(load_config(config_dict(sweep={"p": [0.01]}, sampling={"seed": 99})), config)
    proc = start(tmp_path, config, fast, "--workers", "2")
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 3 and b"--force" in err
    proc = start(tmp_path, config, fast, "--workers", "2", "--force")
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err.decode()


def test_second_run_of_the_same_config_exits_3(tmp_path: Path) -> None:
    """A run whose ledger another run holds exits 3, without suggesting --force (which cannot
    help: the other run keeps the lock)."""
    config = write_config(tmp_path, sweep={"p": [0.01]})
    out = tmp_path / "results" / "sub" / "t.json"
    slow = ("naive=matching", "mle=milp,sleep=0.05:0.05")
    first = start(tmp_path, config, slow, "--workers", "2")
    wait_for_tasks(ledger_path(out), 1, first)
    second = start(tmp_path, config, slow, "--workers", "2")
    _, err = second.communicate(timeout=60)
    first.kill()
    first.communicate(timeout=10)
    text = err.decode()
    assert second.returncode == 3, text
    assert "in use by another writer" in text and "--force" not in text


def test_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = write_config(tmp_path)
    assert main(cli_args(tmp_path, config, "--dry-run", "--points", "p=1", "--workers", "3")) == 0
    text = capsys.readouterr().out
    assert "loop 0   300 shots = 300 patterns x m=1 in 5 blocks of <= 64 patterns" in text
    assert "workers  3" in text
    assert str(tmp_path / "results" / "sub" / "t.json") in text
    assert "673" in text  # loss sites of the d=3 circuit
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "logs").exists()


def test_config_warnings_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    """Config warnings go through logging (so also into the log file), named by the config."""
    with pytest.warns(ConfigWarning):
        config = write_config(tmp_path, decoders={"mle": {"type": "envelope_mle"}})
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConfigWarning)
        assert main(cli_args(tmp_path, config, "--dry-run")) == 0
    capsys.readouterr()
    [message] = [r.getMessage() for r in caplog.records if "loss-pattern limit" in r.getMessage()]
    assert message.startswith(f"{config}: decoders.mle: Envelope-MLE on ROTATED MEMORY")


def test_workers_flag_is_recorded(tmp_path: Path) -> None:
    # Overrides of [stopping] are part of the effective config (and of its hash).
    config = write_config(tmp_path, sweep={"p": [0.01]})
    fast = ("naive=matching", "mle=milp")
    proc = start(
        tmp_path,
        config,
        fast,
        "--workers",
        "2",
        "--max-shots",
        "600",
        "--save-shots",
        "--save-syndromes",
    )
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 0, err.decode()
    result = ResultFile.load(tmp_path / "results" / "sub" / "t.json")
    assert result.config["stopping"]["max_shots"] == 600
    assert result.config["runtime"]["save_shots"] is True
    assert result.config["runtime"]["save_syndromes"] is True
    assert result.points[0].status in ("done", "max_shots")
    assert sum(result.points[0].loop_shots) <= 600
    assert os.listdir(tmp_path / "results" / "sub" / "t.shots")
