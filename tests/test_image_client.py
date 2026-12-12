"""Unit tests for ch13.image_client - pure logic + mocked HTTP.

No real request is ever made: the base URL is the reserved
``https://example.invalid`` and the session is a fake.
"""
import hashlib

import pytest

from ch13.image_client import (
    ArtifactMismatchError,
    ImageClient,
    JobFailedError,
    SubmitError,
    ValidationError,
    extract_task_id,
    job_state,
    node_seconds,
    parse_size,
    strip_task_prefix,
    validate_body,
    verify_artifact,
)

FAKE_BASE = "https://example.invalid"
FAKE_TOKEN = "fake-token-for-tests"


# ---------- size parsing / validation ----------

@pytest.mark.parametrize("size,expected", [
    ("1024x1024", (1024, 1024)),
    ("1344x768", (1344, 768)),
    ("256x2048", (256, 2048)),  # exactly 8:1 is allowed
])
def test_parse_size_ok(size, expected):
    assert parse_size(size) == expected


@pytest.mark.parametrize("size", [
    "1024",          # no separator
    "axb",           # not integers
    "1000x1024",     # not 32-aligned
    "0x1024",        # non-positive
    "32x1024",       # 32:1 exceeds the 8:1 cap
    "",
])
def test_parse_size_rejects(size):
    with pytest.raises(ValidationError):
        parse_size(size)


def test_validate_body_ranges():
    validate_body({"num_inference_steps": 25, "cfg": 1.0, "size": "1024x1024"})
    with pytest.raises(ValidationError):
        validate_body({"num_inference_steps": 0})
    with pytest.raises(ValidationError):
        validate_body({"num_inference_steps": 51})
    with pytest.raises(ValidationError):
        validate_body({"cfg": 20.5})
    with pytest.raises(ValidationError):
        validate_body({"cfg": -0.1})
    with pytest.raises(ValidationError):
        validate_body({"denoise": 1.5})


# ---------- task id / state helpers ----------

def test_strip_task_prefix():
    hex32 = "ab" * 16
    assert strip_task_prefix(f"somenode-{hex32}") == hex32
    assert strip_task_prefix(hex32) == hex32


def test_extract_task_id_variants():
    assert extract_task_id({"task_id": "n1-aa"}) == "n1-aa"
    assert extract_task_id({"job_id": "bb"}) == "bb"
    assert extract_task_id({"id": "cc"}) == "cc"
    with pytest.raises(SubmitError):
        extract_task_id({"other": 1})


def test_job_state_and_node_seconds():
    assert job_state({"state": "SUCCEEDED"}) == "SUCCEEDED"
    assert job_state({"status": "RUNNING"}) == "RUNNING"
    assert job_state({}) == ""
    assert node_seconds({"created_at": 100.0, "updated_at": 190.9}) == 90.9
    assert node_seconds({"created_at": 100.0}) is None


def test_verify_artifact():
    data = b"fake-png-bytes"
    digest = hashlib.sha256(data).hexdigest()
    assert verify_artifact(data, digest) == digest
    assert verify_artifact(data, None) == digest
    with pytest.raises(ArtifactMismatchError):
        verify_artifact(data, "0" * 64)


# ---------- HTTP layer with a fake session ----------

class FakeResponse:
    def __init__(self, payload=None, content=b"", status=200):
        self._payload = payload or {}
        self.content = content
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Serves one submit, one SUCCEEDED poll and one artifact download."""

    def __init__(self, job_payload, artifact=b"img-bytes"):
        self.job_payload = job_payload
        self.artifact = artifact
        self.posts = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append((url, json))
        return FakeResponse({"task_id": "somenode-" + "cd" * 16})

    def get(self, url, headers=None, params=None, timeout=None):
        if url.endswith("/artifact"):
            return FakeResponse(content=self.artifact)
        return FakeResponse(self.job_payload)


def make_client(session):
    return ImageClient(base=FAKE_BASE, token=FAKE_TOKEN, node="",
                       poll_interval=0, session=session)


def test_submit_and_wait_success():
    artifact = b"img-bytes"
    payload = {"state": "SUCCEEDED",
               "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
               "created_at": 10.0, "updated_at": 40.5}
    client = make_client(FakeSession(payload, artifact))
    job_id, data, digest, wall_s, node_s = client.generate("a pump", steps=25)
    assert job_id == "cd" * 16
    assert data == artifact
    assert digest == hashlib.sha256(artifact).hexdigest()
    assert node_s == 30.5
    assert wall_s >= 0


def test_submit_and_wait_status_field_fallback():
    payload = {"status": "SUCCEEDED", "created_at": 0, "updated_at": 5}
    client = make_client(FakeSession(payload))
    job_id, *_ = client.generate("x")
    assert job_id == "cd" * 16


def test_submit_and_wait_job_failed():
    client = make_client(FakeSession({"state": "FAILED", "error": "boom"}))
    with pytest.raises(JobFailedError):
        client.generate("x")


def test_submit_and_wait_hash_mismatch():
    payload = {"state": "SUCCEEDED", "artifact_sha256": "f" * 64,
               "created_at": 0, "updated_at": 1}
    client = make_client(FakeSession(payload))
    with pytest.raises(ArtifactMismatchError):
        client.generate("x")


def test_build_body_defaults_and_edit_image():
    client = make_client(FakeSession({}))
    body = client.build_body("prompt")
    assert body["model"] == "Qwen/Qwen-Image-2.1"
    assert body["num_inference_steps"] == 25 and body["cfg"] == 1.0
    assert body["seed"] == 42 and body["size"] == "1024x1024"
    assert body["node"] == ""
    edit_body = client.build_body("instr", image=b"\x89PNG", denoise=0.7)
    assert edit_body["image"].startswith("data:image/png;base64,")
    assert edit_body["denoise"] == 0.7
