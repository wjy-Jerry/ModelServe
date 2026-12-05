"""NVIDIA GPU inventory and utilization sampling."""
import os
import shutil
import subprocess
from pathlib import Path

GPU_FIELDS = "name,driver_version,utilization.gpu,memory.used,memory.total"


def smi_command():
    system = Path(os.getenv("SystemRoot", "C:/Windows")) / "System32/nvidia-smi.exe"
    wsl = Path("/usr/lib/wsl/lib/nvidia-smi")
    return shutil.which("nvidia-smi") or next(
        (str(path) for path in (system, wsl) if path.is_file()), None
    )


def sample_gpu(binary):
    command = [binary, "--query-gpu=" + GPU_FIELDS, "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True, timeout=5)
    samples = []
    for row in output.splitlines():
        name, driver, utilization, used, total = (field.strip() for field in row.split(","))
        samples.append({"name": name, "driver": driver, "utilization_pct": int(utilization),
                        "used_mib": int(used), "total_mib": int(total)})
    return samples
