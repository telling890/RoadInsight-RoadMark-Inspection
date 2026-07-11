"""Lightweight checks for the competition demo helpers."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import DetectionRecord, export_detection_records, resolve_weights  # noqa: E402


def main() -> None:
    resolved, baseline = resolve_weights(ROOT / "yolo26n.pt")
    assert Path(resolved).name == "yolo26n.pt"
    assert baseline

    record = DetectionRecord(
        timestamp="2026-07-11T12:00:00",
        source="road.jpg",
        frame=1,
        class_name="road_mark_missing",
        confidence=0.91,
        x1=10,
        y1=20,
        x2=100,
        y2=120,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = export_detection_records([record], root / "report.csv")
        assert "road_mark_missing" in csv_path.read_text(encoding="utf-8-sig")
        json_path = export_detection_records([record], root / "report.json", {"model": "best.pt"})
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["metadata"]["model"] == "best.pt"
        assert payload["detections"][0]["confidence"] == 0.91

    print("Demo test passed.")


if __name__ == "__main__":
    main()
