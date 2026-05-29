from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SH_PATH = PROJECT_ROOT / "run.sh"


def _make_env_with_fake_python() -> tuple[dict[str, str], tempfile.TemporaryDirectory[str]]:
    tempdir = tempfile.TemporaryDirectory()
    fake_dir = Path(tempdir.name)
    fake_python = fake_dir / "python3"
    fake_python.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"-\" ]; then exit 0; fi\n"
        "printf 'AM_D02_ENABLE_VIEWER=%s\\n' \"$AM_D02_ENABLE_VIEWER\"\n"
        "printf 'AM_D02_ENABLE_RERUN=%s\\n' \"$AM_D02_ENABLE_RERUN\"\n"
        "printf 'AM_D02_LOWER_HOST=%s\\n' \"$AM_D02_LOWER_HOST\"\n"
        "printf 'AM_D02_LOWER_PORT=%s\\n' \"$AM_D02_LOWER_PORT\"\n"
        "printf 'AM_D02_TCP_TIMEOUT_S=%s\\n' \"$AM_D02_TCP_TIMEOUT_S\"\n"
        "printf 'AM_D02_TCP_CONNECT_TIMEOUT_S=%s\\n' \"$AM_D02_TCP_CONNECT_TIMEOUT_S\"\n"
        "printf 'AM_D02_REAL_CONTROL_HZ=%s\\n' \"$AM_D02_REAL_CONTROL_HZ\"\n"
        "printf 'PYTHON_ARGS\\n'\n"
        "for arg in \"$@\"; do printf '%s\\n' \"$arg\"; done\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_dir}:{env.get('PATH', '')}"
    env["AM_D02_VENV_DIR"] = str(fake_dir / ".venv")
    venv_bin = fake_dir / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_venv_python = venv_bin / "python"
    fake_venv_python.write_text(fake_python.read_text(encoding="utf-8"), encoding="utf-8")
    fake_venv_python.chmod(0o755)
    return env, tempdir


def _run_script(
    *args: str,
    input_text: str = "",
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env, tempdir = _make_env_with_fake_python()
    if env_overrides:
        env.update(env_overrides)
    try:
        return subprocess.run(
            [str(RUN_SH_PATH), *args],
            input=input_text,
            text=True,
            capture_output=True,
            cwd=PROJECT_ROOT,
            env=env,
            check=False,
        )
    finally:
        tempdir.cleanup()


def _fake_python_args(completed: subprocess.CompletedProcess[str]) -> list[str]:
    lines = completed.stdout.strip().splitlines()
    if "PYTHON_ARGS" not in lines:
        return []
    start = len(lines) - 1 - lines[::-1].index("PYTHON_ARGS")
    return lines[start + 1 :]


def test_real_left_routes_to_single_real_entrypoint():
    completed = _run_script("real", "left")

    assert completed.returncode == 0, completed.stderr
    assert _fake_python_args(completed) == ["python/main.py", "--arm", "left"]


def test_real_alias_routes_to_single_real_entrypoint():
    completed = _run_script("real-right")

    assert completed.returncode == 0, completed.stderr
    assert _fake_python_args(completed) == ["python/main.py", "--arm", "right"]


def test_interactive_menu_can_select_real_both():
    completed = _run_script(input_text="3\n")

    assert completed.returncode == 0, completed.stderr
    assert "Real TCP Pinocchio" in completed.stdout
    assert _fake_python_args(completed) == ["python/main.py", "--arm", "both"]


def test_run_sh_rejects_removed_sim_and_mc_modes():
    sim = _run_script("sim")
    mc = _run_script("mc")

    assert sim.returncode != 0
    assert mc.returncode != 0
    assert "当前只支持" in sim.stdout
    assert "当前只支持" in mc.stdout


def test_real_defaults_tcp_environment_and_viewer_policy():
    completed = _run_script("real", "left")

    assert completed.returncode == 0, completed.stderr
    assert "AM_D02_ENABLE_VIEWER=1" in completed.stdout
    assert "AM_D02_ENABLE_RERUN=0" in completed.stdout
    assert "AM_D02_LOWER_HOST=192.168.1.10" in completed.stdout
    assert "AM_D02_LOWER_PORT=5005" in completed.stdout
    assert "AM_D02_TCP_TIMEOUT_S=0.10" in completed.stdout
    assert "AM_D02_TCP_CONNECT_TIMEOUT_S=1.00" in completed.stdout
    assert "AM_D02_REAL_CONTROL_HZ=500" in completed.stdout


def test_real_entrypoint_bootstraps_python_package_path(monkeypatch):
    python_root = str(PROJECT_ROOT / "python")
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != python_root])

    spec = importlib.util.spec_from_file_location(
        "real_entrypoint_under_test",
        PROJECT_ROOT / "python" / "main.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    assert python_root in sys.path
