"""Print what this machine is: ``uv run python -m lethe.env``.

Run it first on every new machine, and paste the output into a lab's notes.
"""

from __future__ import annotations

import platform

import torch

from lethe.device import pick_device


def describe() -> dict:
    device = pick_device()
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            compute_capability=f"{props.major}.{props.minor}",
            vram_gb=round(props.total_memory / 1e9, 2),
            sm_count=props.multi_processor_count,
            cuda_runtime=torch.version.cuda,
            arch_list=torch.cuda.get_arch_list(),
        )
    elif device.type == "mps":
        info.update(
            mps_recommended_max_gb=round(torch.mps.recommended_max_memory() / 1e9, 2),
        )
    return info


def main() -> None:
    info = describe()
    for key, value in info.items():
        print(f"{key:>24}: {value}")
    if info.get("compute_capability") == "12.0":
        sm = "sm_120"
        ok = any(a.startswith("sm_12") for a in info.get("arch_list", []))
        print(f"\n{sm} in this torch build: {'yes' if ok else 'NO, install a newer CUDA build'}")


if __name__ == "__main__":
    main()
