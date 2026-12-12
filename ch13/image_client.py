"""Chapter 13 - hosted image generation / editing API client.

The model (default ``Qwen/Qwen-Image-2.1``) runs on the service side.
This module only submits asynchronous jobs, polls their state, downloads
the artifact and verifies it against the SHA-256 reported by the service:

* submit:  ``POST /v1/images/generations`` or ``POST /v1/images/edits``
  (HTTP 202, response carries ``task_id`` / ``job_id`` / ``id``)
* poll:    ``GET  /v1/jobs/{job_hex}?node=<node>`` - state field is
  ``state`` (``status`` accepted), terminal states ``SUCCEEDED`` /
  ``FAILED``; success payload carries ``artifact_sha256`` plus
  ``created_at`` / ``updated_at`` (node-side seconds = their difference)
* fetch:   ``GET  /v1/jobs/{job_hex}/artifact?node=<node>``

Configuration comes from the environment only - no endpoint, node name
or token is ever hard-coded here:

* ``IMAGE_API_BASE``  - service base URL (no default)
* ``IMAGE_API_TOKEN`` - bearer token (no default)
* ``IMAGE_API_NODE``  - service node name (default: empty string; set it
  to whatever your own deployment calls the node)
* ``IMAGE_MODEL``     - model name (default ``Qwen/Qwen-Image-2.1``)

Run through the helpers :func:`generate` and :func:`edit`, or use
:func:`submit_and_wait` directly when you need the raw job record.
"""

from __future__ import annotations

import base64
import hashlib
import os
import time
from pathlib import Path
from typing import Any

import requests

DEFAULT_MODEL = "Qwen/Qwen-Image-2.1"
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, extra parts, text, watermark"
)
GENERATIONS_PATH = "/v1/images/generations"
EDITS_PATH = "/v1/images/edits"

MIN_STEPS, MAX_STEPS = 1, 50
MIN_CFG, MAX_CFG = 0.0, 20.0
SIZE_ALIGNMENT = 32
MAX_ASPECT_RATIO = 8.0


class ImageClientError(Exception):
    """Base class for every error raised by this module."""


class ConfigError(ImageClientError):
    """Required environment configuration is missing."""


class ValidationError(ImageClientError, ValueError):
    """A request parameter failed local validation."""


class SubmitError(ImageClientError):
    """The service rejected (or never accepted) a job submission."""


class JobFailedError(ImageClientError):
    """The job reached a terminal failure state on the service."""


class JobTimeoutError(ImageClientError):
    """The job did not reach a terminal state within ``wait_limit``."""


class ArtifactMismatchError(ImageClientError):
    """The downloaded artifact does not match ``artifact_sha256``."""


def parse_size(size: str) -> tuple[int, int]:
    """Parse a ``"WxH"`` size string and validate it.

    Both dimensions must be positive, aligned to 32 pixels, and the
    aspect ratio must not exceed 8:1 in either direction.

    Raises:
        ValidationError: if the string is malformed or out of bounds.
    """
    if not isinstance(size, str) or "x" not in size:
        raise ValidationError(f"size must look like '1024x1024', got {size!r}")
    raw_w, raw_h = size.lower().split("x", 1)
    try:
        width, height = int(raw_w), int(raw_h)
    except ValueError as exc:
        raise ValidationError(f"size dimensions must be integers: {size!r}") from exc
    if width <= 0 or height <= 0:
        raise ValidationError(f"size dimensions must be positive: {size!r}")
    if width % SIZE_ALIGNMENT or height % SIZE_ALIGNMENT:
        raise ValidationError(
            f"size dimensions must align to {SIZE_ALIGNMENT}: {size!r}"
        )
    ratio = max(width, height) / min(width, height)
    if ratio > MAX_ASPECT_RATIO:
        raise ValidationError(
            f"aspect ratio {ratio:.2f}:1 exceeds the {MAX_ASPECT_RATIO:.0f}:1 limit: {size!r}"
        )
    return width, height


def validate_body(body: dict[str, Any]) -> dict[str, Any]:
    """Validate the generation parameters of a request body in place.

    Checks ``num_inference_steps`` (1-50), ``cfg`` (0-20) and ``size``
    (see :func:`parse_size`) when present. Returns the body unchanged.
    """
    steps = body.get("num_inference_steps")
    if steps is not None and not (MIN_STEPS <= int(steps) <= MAX_STEPS):
        raise ValidationError(
            f"num_inference_steps must be {MIN_STEPS}-{MAX_STEPS}, got {steps}"
        )
    cfg = body.get("cfg")
    if cfg is not None and not (MIN_CFG <= float(cfg) <= MAX_CFG):
        raise ValidationError(f"cfg must be {MIN_CFG}-{MAX_CFG}, got {cfg}")
    if body.get("size") is not None:
        parse_size(str(body["size"]))
    denoise = body.get("denoise")
    if denoise is not None and not (0.0 <= float(denoise) <= 1.0):
        raise ValidationError(f"denoise must be 0.0-1.0, got {denoise}")
    return body


def strip_task_prefix(task_id: str) -> str:
    """Return the bare job hex from a task id.

    Task ids look like ``<node>-<32 hex chars>`` on some deployments and
    are already bare hex on others; both forms are accepted.
    """
    return str(task_id).split("-", 1)[-1] if "-" in str(task_id) else str(task_id)


def extract_task_id(submitted: dict[str, Any]) -> str:
    """Pull the task identifier out of a submit response.

    Accepts ``task_id``, ``job_id`` or ``id`` (in that order) and returns
    the full identifier as submitted; use :func:`strip_task_prefix` for
    the bare job hex used in the job URLs.
    """
    for key in ("task_id", "job_id", "id"):
        if submitted.get(key):
            return str(submitted[key])
    raise SubmitError(f"submit response carries no task id: {submitted!r}")


def job_state(result: dict[str, Any]) -> str:
    """Return the job state from a poll response (``state`` or ``status``)."""
    return str(result.get("state") or result.get("status") or "")


def node_seconds(result: dict[str, Any]) -> float | None:
    """Node-side execution seconds from ``created_at`` / ``updated_at``."""
    created, updated = result.get("created_at"), result.get("updated_at")
    if created is None or updated is None:
        return None
    return round(float(updated) - float(created), 1)


def verify_artifact(data: bytes, expected_sha256: str | None) -> str:
    """Hash ``data`` and compare it with the service-reported digest.

    Returns the computed hex digest. Raises :class:`ArtifactMismatchError`
    when an expected digest was provided and does not match.
    """
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ArtifactMismatchError(
            f"artifact sha256 mismatch: computed {digest}, "
            f"service reported {expected_sha256}"
        )
    return digest


def image_data_uri(image: bytes | str | Path) -> str:
    """Encode image bytes (or a path to an image file) as a data URI."""
    if isinstance(image, (str, Path)):
        raw = Path(image).read_bytes()
    else:
        raw = bytes(image)
    return "data:image/png;base64," + base64.b64encode(raw).decode()


class ImageClient:
    """Client for the hosted image API, configured from the environment.

    Args:
        base: Service base URL; defaults to ``IMAGE_API_BASE``.
        token: Bearer token; defaults to ``IMAGE_API_TOKEN``.
        node: Service node name; defaults to ``IMAGE_API_NODE`` (empty
            string when unset - fill in your own deployment's node).
        model: Model name; defaults to ``IMAGE_MODEL`` or
            ``Qwen/Qwen-Image-2.1``.
        poll_interval: Seconds between state polls.
        session: Optional ``requests`` session (injectable for tests).
    """

    def __init__(
        self,
        base: str | None = None,
        token: str | None = None,
        node: str | None = None,
        model: str | None = None,
        poll_interval: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base = (base if base is not None else os.environ.get("IMAGE_API_BASE", "")).rstrip("/")
        self.token = token if token is not None else os.environ.get("IMAGE_API_TOKEN", "")
        self.node = node if node is not None else os.environ.get("IMAGE_API_NODE", "")
        self.model = model or os.environ.get("IMAGE_MODEL", DEFAULT_MODEL)
        self.poll_interval = poll_interval
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        if not self.base:
            raise ConfigError("IMAGE_API_BASE is not set")
        if not self.token:
            raise ConfigError("IMAGE_API_TOKEN is not set")
        return {
            "Authorization": f"Bearer {self.token}",
            "Idempotency-Key": f"book5-{time.time_ns()}",
        }

    def submit_and_wait(
        self, path: str, body: dict[str, Any], wait_limit: float = 900
    ) -> tuple[str, bytes, str, float, float | None]:
        """Submit one job and wait for its artifact.

        Args:
            path: ``/v1/images/generations`` or ``/v1/images/edits``.
            body: Request body (validated before submission).
            wait_limit: Maximum wall-clock seconds to poll.

        Returns:
            ``(job_id, data, digest, wall_s, node_s)`` - the bare job
            hex, the artifact bytes, their SHA-256, the wall-clock
            seconds from submit to download, and the node-side seconds
            (``None`` when the service did not report timestamps).

        Raises:
            SubmitError: submission failed or returned no task id.
            JobFailedError: the job ended FAILED / CANCELLED.
            JobTimeoutError: no terminal state within ``wait_limit``.
            ArtifactMismatchError: downloaded bytes fail verification.
        """
        validate_body(body)
        headers = self._headers()
        t0 = time.time()
        try:
            resp = self.session.post(
                f"{self.base}{path}", headers=headers, json=body, timeout=300
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise SubmitError(f"submit to {path} failed: {exc}") from exc
        task_id = extract_task_id(resp.json())
        job_id = strip_task_prefix(task_id)

        result: dict[str, Any] = {}
        status = ""
        while time.time() - t0 < wait_limit:
            time.sleep(self.poll_interval)
            try:
                query = self.session.get(
                    f"{self.base}/v1/jobs/{job_id}",
                    headers=headers,
                    params={"node": self.node},
                    timeout=60,
                )
                query.raise_for_status()
            except requests.RequestException as exc:
                raise SubmitError(f"polling job {job_id} failed: {exc}") from exc
            result = query.json()
            status = job_state(result)
            if status == "SUCCEEDED":
                break
            if status in ("FAILED", "CANCELLED"):
                raise JobFailedError(f"image job failed: {result!r:.500}")
        else:
            raise JobTimeoutError(
                f"job {job_id} still {status or 'PENDING'} after {wait_limit}s"
            )

        try:
            artifact = self.session.get(
                f"{self.base}/v1/jobs/{job_id}/artifact",
                headers=headers,
                params={"node": self.node},
                timeout=300,
            )
            artifact.raise_for_status()
        except requests.RequestException as exc:
            raise SubmitError(f"downloading artifact {job_id} failed: {exc}") from exc
        data = artifact.content
        digest = verify_artifact(data, result.get("artifact_sha256"))
        wall_s = round(time.time() - t0, 1)
        return job_id, data, digest, wall_s, node_seconds(result)

    def build_body(
        self,
        prompt: str,
        *,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        steps: int = 25,
        cfg: float = 1.0,
        seed: int = 42,
        size: str = "1024x1024",
        sampler_name: str = "euler",
        scheduler: str = "simple",
        denoise: float | None = None,
        image: bytes | str | Path | None = None,
    ) -> dict[str, Any]:
        """Assemble a validated request body from friendly parameters."""
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_inference_steps": steps,
            "cfg": cfg,
            "seed": seed,
            "size": size,
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "node": self.node,
        }
        if denoise is not None:
            body["denoise"] = denoise
        if image is not None:
            body["image"] = image_data_uri(image)
        return validate_body(body)

    def generate(
        self, prompt: str, wait_limit: float = 900, **kwargs: Any
    ) -> tuple[str, bytes, str, float, float | None]:
        """Text-to-image: build the body and submit it for generation."""
        body = self.build_body(prompt, **kwargs)
        return self.submit_and_wait(GENERATIONS_PATH, body, wait_limit=wait_limit)

    def edit(
        self,
        image: bytes | str | Path,
        instruction: str,
        wait_limit: float = 1500,
        **kwargs: Any,
    ) -> tuple[str, bytes, str, float, float | None]:
        """Instruction / image-to-image edit of an existing image.

        ``kwargs`` accepts the same parameters as :meth:`build_body`;
        pass ``denoise`` for image-to-image strength control.
        """
        kwargs.setdefault("steps", 40)
        kwargs.setdefault("seed", 7)
        body = self.build_body(instruction, image=image, **kwargs)
        return self.submit_and_wait(EDITS_PATH, body, wait_limit=wait_limit)


def submit_and_wait(
    path: str, body: dict[str, Any], wait_limit: float = 900
) -> tuple[str, bytes, str, float, float | None]:
    """Module-level shortcut matching the chapter 13 notebook form.

    Builds an :class:`ImageClient` from the environment and delegates to
    :meth:`ImageClient.submit_and_wait`.
    """
    return ImageClient().submit_and_wait(path, body, wait_limit=wait_limit)


def generate(prompt: str, wait_limit: float = 900, **kwargs: Any):
    """Module-level text-to-image shortcut (environment-configured)."""
    return ImageClient().generate(prompt, wait_limit=wait_limit, **kwargs)


def edit(image: bytes | str | Path, instruction: str, wait_limit: float = 1500, **kwargs: Any):
    """Module-level edit shortcut (environment-configured)."""
    return ImageClient().edit(image, instruction, wait_limit=wait_limit, **kwargs)
