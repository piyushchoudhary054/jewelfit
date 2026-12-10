"""Phase 0 Environment Audit Script.

Inspects OS, CPU, RAM, GPU/VRAM, Python, Node, FFmpeg, and COLMAP CUDA status
without modifying system settings, writing docs/environment_report.md.
"""

from __future__ import annotations

import datetime as dt
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except FileNotFoundError:
        return 127, f"Command not found: {cmd[0]}"
    except Exception as exc:  # pragma: no cover
        return 1, f"Error running {' '.join(cmd)}: {exc}"


def get_ram_gb() -> str:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return f"{(pages * page_size) / (1024 ** 3):.2f} GB"
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return f"{stat.ullTotalPhys / (1024 ** 3):.2f} GB"
    except Exception as exc:
        return f"Unknown ({exc})"
    return "Unknown"


def check_colmap() -> tuple[bool, str]:
    colmap_bin = shutil.which("colmap")
    if not colmap_bin:
        return (
            False,
            "No system `colmap` binary found on PATH. Note: pip `pycolmap` on Windows "
            "is typically CPU-only and cannot run CUDA dense MVS (`patch_match_stereo`). "
            "Pipeline will default to `neural_fallback` unless a CUDA COLMAP binary is added.",
        )
    rc, out = run_cmd([colmap_bin, "patch_match_stereo", "-h"])
    has_cuda = rc == 0 and ("gpu_index" in out.lower() or "cuda" in out.lower())
    detail = (
        f"Found binary: `{colmap_bin}` | patch_match_stereo exit={rc} | "
        f"CUDA dense MVS supported={has_cuda}"
    )
    return has_cuda, detail


def generate_report(output_path: Path = Path("docs/environment_report.md")) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    disk = shutil.disk_usage(".")
    free_gb = disk.free / (1024 ** 3)

    _, smi_out = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader",
        ]
    )
    _, node_out = run_cmd(["node", "-v"])
    _, npm_out = run_cmd(["npm", "-v"])
    _, ffmpeg_out = run_cmd(["ffmpeg", "-version"])
    ffmpeg_first = ffmpeg_out.splitlines()[0] if ffmpeg_out else "Not installed"
    colmap_cuda, colmap_detail = check_colmap()

    flame_present = (Path("models/flame/generic_model.pkl")).exists()

    report = f"""# JewelFit — Phase 0 Environment Audit Report

- **Generated (UTC):** `{now}`
- **OS:** `{platform.platform()}`
- **CPU Cores:** `{os.cpu_count()}`
- **System RAM:** `{get_ram_gb()}`
- **Free Workspace Disk Space:** `{free_gb:.2f} GB`

## GPU & CUDA Status
```text
{smi_out}
```
- **6 GB VRAM Guardrail Active:** `True` (`max_image_size = 1024`)

## Toolchains & Binaries
- **Python Executable:** `{sys.executable}` (`{sys.version.split()[0]}`)
- **Node.js:** `{node_out}`
- **npm:** `{npm_out}`
- **FFmpeg:** `{ffmpeg_first}`
- **COLMAP CUDA Dense MVS:** `{colmap_cuda}` — {colmap_detail}
- **FLAME Model Present (`models/flame/generic_model.pkl`):** `{flame_present}` (using `parametric_proxy` until user supplies FLAME)
"""
    output_path.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    text = generate_report()
    print(text)
