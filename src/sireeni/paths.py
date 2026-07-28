from __future__ import annotations

from pathlib import Path

# All paths are relative to the current working directory. Scripts are meant
# to be run from the repository root (see README.md), matching the relative
# paths historically used in the source notebook.
OUTPUTS_ROOT = Path("outputs")


def run_dir(run_name: str) -> Path:
    return OUTPUTS_ROOT / run_name


def store_path(run_name: str) -> Path:
    return run_dir(run_name) / "store"


def store_sync_path(run_name: str) -> Path:
    return run_dir(run_name) / "store.sync"


def checkpoint_dir(run_name: str, slot: str = None) -> Path:
    base = run_dir(run_name) / "checkpoints"
    return base / slot if slot else base


def csv_log_dir(run_name: str, slot: str = None) -> Path:
    base = run_dir(run_name) / "csv_logs"
    return base / slot if slot else base


def config_copy_path(run_name: str) -> Path:
    return run_dir(run_name) / "config.yaml"


def plots_dir(run_name: str, variant: str = None) -> Path:
    return run_dir(run_name) / (f"plots_{variant}" if variant else "plots")


def next_checkpoint_slot(run_name: str, analysis_mode: str) -> str:
    """Pick the next free "<analysis_mode>_<N>" slot under checkpoints/, so retraining
    the same store with different settings never overwrites a previous run's checkpoint
    (existing un-suffixed "<analysis_mode>" dirs from before this scheme are ignored,
    not treated as a numbered slot)."""
    base = checkpoint_dir(run_name)
    prefix = f"{analysis_mode}_"
    nums = [
        int(p.name[len(prefix):])
        for p in (base.iterdir() if base.exists() else [])
        if p.is_dir() and p.name.startswith(prefix) and p.name[len(prefix):].isdigit()
    ]
    return f"{prefix}{max(nums, default=0) + 1}"


def slot_variant(slot: str, analysis_mode: str) -> str:
    """Inverse of next_checkpoint_slot: extract the "<N>" tag from a "<analysis_mode>_<N>"
    slot name, or None for a legacy un-suffixed "<analysis_mode>" slot."""
    prefix = f"{analysis_mode}_"
    return slot[len(prefix):] if slot.startswith(prefix) else None
