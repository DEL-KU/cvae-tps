"""Repository inputs and destinations for new workflow output."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


def run_directory(task):
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "runs" / task / f"{stamp}-{uuid4().hex[:8]}"


def output_directory(path, task):
    """Resolve a custom destination while protecting distributed inputs."""
    path = Path(path).resolve() if path is not None else run_directory(task)
    if any(path.is_relative_to(root) for root in (ARTIFACTS, ROOT / "data")):
        raise ValueError(f"Choose a writable run destination outside the retained inputs: {path}")
    return path
