"""Unit tests for ch14.controllable - edges, records, batch isolation."""
import numpy as np
import pytest

from ch14.controllable import (
    STATE_INSTRUCTIONS,
    batch_edit,
    build_record,
    count_edge_pixels,
    extract_edges,
)


def test_state_instructions_three_states():
    slugs = [slug for slug, _ in STATE_INSTRUCTIONS]
    assert slugs == ["normal", "warning", "alarm"]
    assert all(isinstance(text, str) and text for _, text in STATE_INSTRUCTIONS)


def test_count_edge_pixels():
    edges = np.zeros((4, 5), dtype=np.uint8)
    edges[0, 0] = 255
    edges[3, 4] = 255
    assert count_edge_pixels(edges) == 2
    assert count_edge_pixels(np.zeros((3, 3), dtype=np.uint8)) == 0


def test_extract_edges_synthetic(tmp_path):
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(img, (16, 16), (48, 48), 255, -1)  # white square -> border edges
    src = tmp_path / "square.png"
    cv2.imwrite(str(src), img)
    edges, count = extract_edges(src, 100, 200)
    assert edges.shape == (64, 64)
    assert count > 0
    assert count == count_edge_pixels(edges)
    edges_lo, count_lo = extract_edges(src, 50, 150)
    assert count_lo >= 0 and edges_lo.shape == (64, 64)


def test_extract_edges_bad_thresholds(tmp_path):
    with pytest.raises(ValueError):
        extract_edges(tmp_path / "x.png", 200, 100)


def test_build_record_shape():
    rec = build_record("alarm", "instr", "job1", "ab" * 32, 12.0, 9.5, "alarm.png")
    assert rec == {"slug": "alarm", "instruction": "instr", "job_id": "job1",
                   "artifact_sha256": "ab" * 32, "wall_s": 12.0, "node_s": 9.5,
                   "output": "alarm.png", "status": "SUCCEEDED"}


def test_batch_edit_saves_each_and_isolates_failures(tmp_path):
    base = tmp_path / "base.png"
    base.write_bytes(b"base-bytes")

    def fake_edit(image_bytes, instruction, steps=40, seed=7):
        assert image_bytes == b"base-bytes"
        if "fail" in instruction:
            raise RuntimeError("service said no")
        return "job-" + instruction[:4], b"out:" + instruction.encode(), \
            "sha-" + instruction[:4], 1.0, 0.5

    instructions = [("ok_a", "paint it blue"), ("bad", "fail please"),
                    ("ok_b", "paint it red")]
    records = batch_edit(base, instructions, out_dir=tmp_path / "out",
                         edit_fn=fake_edit)
    assert [r["status"] for r in records] == ["SUCCEEDED", "FAILED", "SUCCEEDED"]
    assert records[1]["error"] == "service said no"
    assert (tmp_path / "out" / "ok_a.png").read_bytes() == b"out:paint it blue"
    assert (tmp_path / "out" / "ok_b.png").read_bytes() == b"out:paint it red"
    assert records[0]["output"] == "ok_a.png"
