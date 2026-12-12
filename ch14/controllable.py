"""Chapter 14 - controllable generation on top of the hosted image API.

Chapter 13's client submits free-form generations and edits. This
chapter adds structure control without any local model: an edge map is
extracted locally with OpenCV, sent to the edits endpoint as a data URI,
and the ``denoise`` parameter decides how strongly the output follows
the input layout. On top of that, :func:`batch_edit` applies a list of
state instructions to one base image, saving every result separately
and isolating failures so one bad job never sinks the batch.

This module never imports diffusers or torch: all generation happens on
the service side through :class:`ch13.image_client.ImageClient`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13.image_client import ImageClient, image_data_uri  # noqa: E402

#: The three panel states used throughout the chapter's batch edits.
#: Each entry is ``(slug, instruction)`` - the slug names the output
#: file, the instruction is the edit prompt sent to the service.
STATE_INSTRUCTIONS: tuple[tuple[str, str], ...] = (
    (
        "normal",
        "keep the panel as it is, all gauges in the green zone, "
        "no warning lights on, technical photo",
    ),
    (
        "warning",
        "move one gauge needle into the yellow warning zone and switch "
        "on one amber warning light, keep everything else unchanged",
    ),
    (
        "alarm",
        "move the main gauge needle into the red zone and switch on the "
        "red alarm light above the panel, keep everything else unchanged",
    ),
)


def extract_edges(
    image_path: str | Path, low: int = 100, high: int = 200
) -> tuple[np.ndarray, int]:
    """Extract a Canny edge map from an image file.

    Args:
        image_path: Source image (any format OpenCV reads).
        low / high: Canny hysteresis thresholds.

    Returns:
        ``(edges, pixel_count)`` - the single-channel edge map as a
        ``uint8`` array (255 on edges, 0 elsewhere) and the number of
        edge pixels, which is the cheapest layout-density readout for
        comparing threshold pairs.

    Raises:
        FileNotFoundError: the image cannot be read.
        ValueError: thresholds are not ordered ``0 <= low < high``.
    """
    if not (0 <= low < high):
        raise ValueError(f"Canny thresholds must satisfy 0 <= low < high, got {low}/{high}")
    import cv2

    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    edges = cv2.Canny(img, low, high)
    return edges, int(np.count_nonzero(edges))


def count_edge_pixels(edges: np.ndarray) -> int:
    """Count non-zero (edge) pixels in an edge map."""
    return int(np.count_nonzero(edges))


def build_record(
    slug: str,
    instruction: str,
    job_id: str,
    digest: str,
    wall_s: float,
    node_s: float | None,
    output: str,
) -> dict[str, Any]:
    """Assemble one batch-edit record (kept separate for testability)."""
    return {
        "slug": slug,
        "instruction": instruction,
        "job_id": job_id,
        "artifact_sha256": digest,
        "wall_s": wall_s,
        "node_s": node_s,
        "output": output,
        "status": "SUCCEEDED",
    }


def batch_edit(
    base_image: str | Path,
    instructions: list[tuple[str, str]] | tuple[tuple[str, str], ...] = STATE_INSTRUCTIONS,
    client: ImageClient | None = None,
    out_dir: str | Path = ".",
    *,
    steps: int = 40,
    seed: int = 7,
    edit_fn: Callable[..., tuple[str, bytes, str, float, float | None]] | None = None,
) -> list[dict[str, Any]]:
    """Apply several edit instructions to one base image, one job each.

    Every instruction is submitted separately; its artifact is written
    to ``out_dir / f"{slug}.png"`` and described by one record dict.
    A failing instruction produces a record with ``status: "FAILED"``
    and the error text, and the batch continues with the next one.

    Args:
        base_image: Path to the image every edit starts from.
        instructions: ``(slug, instruction)`` pairs; defaults to the
            three panel states in :data:`STATE_INSTRUCTIONS`.
        client: An :class:`ImageClient`; one is built from the
            environment when omitted.
        out_dir: Directory for the per-state output images.
        edit_fn: Injectable edit callable (used by tests); defaults to
            ``client.edit``.

    Returns:
        One record per instruction, in submission order.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_edit = edit_fn or (client or ImageClient()).edit
    base_bytes = Path(base_image).read_bytes()

    records: list[dict[str, Any]] = []
    for slug, instruction in instructions:
        try:
            job_id, data, digest, wall_s, node_s = run_edit(
                base_bytes, instruction, steps=steps, seed=seed
            )
            target = out / f"{slug}.png"
            target.write_bytes(data)
            records.append(
                build_record(slug, instruction, job_id, digest, wall_s, node_s, target.name)
            )
        except Exception as exc:  # failure isolation: record and continue
            records.append(
                {"slug": slug, "instruction": instruction, "status": "FAILED", "error": str(exc)}
            )
    return records


__all__ = [
    "STATE_INSTRUCTIONS",
    "extract_edges",
    "count_edge_pixels",
    "build_record",
    "batch_edit",
    "image_data_uri",
]
