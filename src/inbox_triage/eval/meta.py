"""Run metadata recorded with every result file: hardware, versions, commit."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def _cmd(args: list[str]) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu_model() -> str:
    if sys.platform == "darwin":
        return _cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _ram_gb() -> float:
    try:
        return round(
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1
        )
    except (ValueError, OSError, AttributeError):
        return 0.0


def command_line() -> str:
    """How this process was started, as a reader would retype it."""
    argv = list(sys.argv)
    if argv and Path(argv[0]).name == "inbox-triage":
        return "uv run inbox-triage " + " ".join(argv[1:])
    if argv and argv[0].endswith(".py"):
        return "uv run python " + " ".join(argv)
    return " ".join(argv)


def run_metadata(extra: dict | None = None) -> dict:
    """Everything needed to say where and with what a number was measured."""
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": command_line(),
        "hardware": {
            "machine": platform.machine(),
            "cpu": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "ram_gb": _ram_gb(),
            "os": f"{platform.system()} {platform.release()}",
        },
        "versions": {
            "python": platform.python_version(),
            "inbox_triage_agent": _version("inbox-triage-agent"),
            "langgraph": _version("langgraph"),
            "pydantic": _version("pydantic"),
            "numpy": _version("numpy"),
            "claude_cli": _cmd(["claude", "--version"]),
        },
        "git_commit": _cmd(["git", "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(
            _cmd(["git", "status", "--porcelain", "--untracked-files=no"])
        ),
        **(extra or {}),
    }


def hardware_label(meta: dict) -> str:
    hw = meta.get("hardware", {})
    return f"{hw.get('cpu') or hw.get('machine')}, {hw.get('ram_gb')} GB RAM"
