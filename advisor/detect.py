"""Local-only OS hardware detection. Never detect the host of a deployed Space."""

import csv
import io
import os
import platform
import subprocess
from dataclasses import dataclass

from advisor.hardware_db import enrich
from chat.fallback import followups
from chat.specs import HardwareSpec


@dataclass
class Detection:
    spec: HardwareSpec
    message: str


def _run(command):
    return subprocess.run(command, capture_output=True, text=True, timeout=8, check=True).stdout


def detect_local(runner=None, system=None, hosted=None):
    hosted = bool(os.getenv("SPACE_ID")) if hosted is None else hosted
    if hosted:
        return Detection(
            HardwareSpec(),
            "Automatic detection is available only on the local app. "
            "On this hosted app, describe your own computer instead.",
        )
    runner = runner or _run
    system = system or platform.system()
    spec = HardwareSpec()
    notes = []
    try:
        if system == "Windows":
            value = runner(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ]
            )
            spec.ram_gb = float(value.strip()) / 1e9
        elif system == "Darwin":
            spec.ram_gb = float(runner(["sysctl", "-n", "hw.memsize"]).strip()) / 1e9
            chip = runner(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
            spec.chip = chip
            if "Apple" in chip:
                spec.device_type, spec.unified_memory = "metal", True
        else:
            spec.ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        if spec.ram_gb:
            spec.evidence["ram_gb"] = "measured: local OS physical memory bytes / 1e9 (decimal GB)."
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        notes.append("System memory could not be read; enter it under Hardware details.")
    if spec.device_type != "metal":
        try:
            output = runner(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
            )
            devices = list(csv.reader(io.StringIO(output.strip())))
            name, mib = devices[0][:2]
            spec.chip, spec.device_type = name.strip(), "cuda"
            spec.vram_gb = float(mib.strip()) * 1024**2 / 1e9
            spec.evidence["vram_gb"] = "measured: local nvidia-smi total VRAM MiB converted to GB."
            if len(devices) > 1:
                notes.append(
                    "Multiple NVIDIA GPUs found; using the first GPU, without pooling VRAM."
                )
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            notes.append(
                "GPU detection was unavailable. Choose your computer type in Hardware details."
            )
    spec.hardware_name = spec.chip
    spec = enrich(spec, spec.chip or "")
    spec.clarification_questions = followups(spec)
    message = "Read this computer's available hardware information. " + " ".join(notes)
    return Detection(spec, message.strip())
