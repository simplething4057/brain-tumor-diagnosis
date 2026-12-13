"""
단위 테스트: validation/validate_model.py
- ValidationResult 데이터클래스
- compute_metrics 메트릭 계산
- _discover_cases_from_subdirs / _discover_cases_from_manifest 케이스 수집
"""
import csv
import sys
import pytest
from pathlib import Path


# validation 모듈 경로 등록
_backend_root = Path(__file__).resolve().parents[2]
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))


class TestValidationResult:
    def test_correct_flag_true_when_labels_match(self):
        from validation.validate_model import ValidationResult
        r = ValidationResult(
            subject_id="s1", true_label="GLI", predicted_label="GLI",
            confidence=0.9, gli_prob=0.9, men_prob=0.05, met_prob=0.05,
        )
        assert r.correct is True

    def test_correct_flag_false_when_labels_differ(self):
        from validation.validate_model import ValidationResult
        r = ValidationResult(
            subject_id="s2", true_label="GLI", predicted_label="MEN",
            confidence=0.6, gli_prob=0.3, men_prob=0.6, met_prob=0.1,
        )
        assert r.correct is False


class TestComputeMetrics:
    def _make_results(self, pairs: list[tuple[str, str]]):
        from validation.validate_model import ValidationResult
        results = []
        for i, (true, pred) in enumerate(pairs):
            prob = {"GLI": 0.0, "MEN": 0.0, "MET": 0.0}
            prob[pred] = 0.9
            remaining = [c for c in prob if c != pred]
            prob[remaining[0]] = 0.05
            prob[remaining[1]] = 0.05
            results.append(ValidationResult(
                subject_id=f"s{i}",
                true_label=true,
                predicted_label=pred,
                confidence=0.9,
                gli_prob=prob["GLI"],
                men_prob=prob["MEN"],
                met_prob=prob["MET"],
            ))
        return results

    def test_perfect_accuracy(self):
        from validation.validate_model import compute_metrics
        results = self._make_results([
            ("GLI", "GLI"), ("MEN", "MEN"), ("MET", "MET"),
        ])
        m = compute_metrics(results)
        assert m["accuracy"] == 1.0

    def test_zero_accuracy(self):
        from validation.validate_model import compute_metrics
        results = self._make_results([
            ("GLI", "MEN"), ("MEN", "MET"), ("MET", "GLI"),
        ])
        m = compute_metrics(results)
        assert m["accuracy"] == 0.0

    def test_partial_accuracy(self):
        from validation.validate_model import compute_metrics
        # 4개 중 3개 맞음 → 75%
        results = self._make_results([
            ("GLI", "GLI"), ("MEN", "MEN"), ("MET", "MET"), ("GLI", "MEN"),
        ])
        m = compute_metrics(results)
        assert m["accuracy"] == pytest.approx(0.75, rel=1e-3)

    def test_metrics_contains_required_keys(self):
        from validation.validate_model import compute_metrics
        results = self._make_results([("GLI", "GLI"), ("MEN", "MEN")])
        m = compute_metrics(results)
        for key in ("n_cases", "accuracy", "macro_precision", "macro_recall",
                    "macro_f1", "per_class", "confusion_matrix"):
            assert key in m, f"키 '{key}' 없음"

    def test_per_class_has_all_classes(self):
        from validation.validate_model import compute_metrics
        results = self._make_results([
            ("GLI", "GLI"), ("MEN", "MEN"), ("MET", "MET"),
        ])
        m = compute_metrics(results)
        for cls in ("GLI", "MEN", "MET"):
            assert cls in m["per_class"]

    def test_confusion_matrix_shape(self):
        from validation.validate_model import compute_metrics
        results = self._make_results([
            ("GLI", "GLI"), ("MEN", "MEN"), ("MET", "GLI"),
        ])
        m = compute_metrics(results)
        cm = m["confusion_matrix"]
        assert cm["labels"] == ["GLI", "MEN", "MET"]
        assert len(cm["matrix"]) == 3
        assert all(len(row) == 3 for row in cm["matrix"])

    def test_empty_results(self):
        from validation.validate_model import compute_metrics
        m = compute_metrics([])
        assert "error" in m

    def test_macro_f1_range(self):
        from validation.validate_model import compute_metrics
        results = self._make_results([
            ("GLI", "GLI"), ("MEN", "GLI"), ("MET", "MET"),
        ])
        m = compute_metrics(results)
        assert 0.0 <= m["macro_f1"] <= 1.0


class TestDiscoverCases:
    def test_discover_from_subdirs(self, tmp_path):
        from validation.validate_model import _discover_cases_from_subdirs
        # 디렉토리 구조 생성
        for label in ("GLI", "MEN", "MET"):
            for i in range(2):
                subject_dir = tmp_path / label / f"{label.lower()}_{i:03d}"
                subject_dir.mkdir(parents=True)
                (subject_dir / f"{label.lower()}_{i:03d}-seg.nii.gz").write_bytes(b"fake")

        cases = _discover_cases_from_subdirs(tmp_path)
        assert len(cases) == 6
        labels_found = {label for _, label, _ in cases}
        assert labels_found == {"GLI", "MEN", "MET"}

    def test_discover_from_manifest(self, tmp_path):
        from validation.validate_model import _discover_cases_from_manifest

        # fake seg 파일 생성
        cases_dir = tmp_path / "cases"
        cases_dir.mkdir()
        rows = []
        for label in ("GLI", "MEN", "MET"):
            subject_id = f"{label.lower()}_001"
            seg = cases_dir / f"{subject_id}-seg.nii.gz"
            seg.write_bytes(b"fake")
            rows.append({
                "subject_id": subject_id,
                "label": label,
                "seg_path": f"cases/{subject_id}-seg.nii.gz",
            })

        manifest = tmp_path / "manifest.csv"
        with open(manifest, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject_id", "label", "seg_path"])
            writer.writeheader()
            writer.writerows(rows)

        cases = _discover_cases_from_manifest(tmp_path)
        assert len(cases) == 3
        assert {label for _, label, _ in cases} == {"GLI", "MEN", "MET"}

    def test_missing_seg_file_skipped(self, tmp_path):
        from validation.validate_model import _discover_cases_from_subdirs
        # seg 파일 없이 빈 디렉토리만
        (tmp_path / "GLI" / "empty_subject").mkdir(parents=True)
        cases = _discover_cases_from_subdirs(tmp_path)
        assert len(cases) == 0

    def test_nonexistent_label_dirs_ignored(self, tmp_path):
        from validation.validate_model import _discover_cases_from_subdirs
        # MET 폴더만 존재
        subject_dir = tmp_path / "MET" / "met_001"
        subject_dir.mkdir(parents=True)
        (subject_dir / "met_001-seg.nii.gz").write_bytes(b"fake")

        cases = _discover_cases_from_subdirs(tmp_path)
        assert len(cases) == 1
        assert cases[0][1] == "MET"


class TestCreateSampleManifest:
    def test_creates_csv_file(self, tmp_path):
        from validation.kaggle_data import create_sample_manifest
        manifest = create_sample_manifest(tmp_path, n_per_class=3)
        assert manifest.exists()

    def test_manifest_has_correct_rows(self, tmp_path):
        from validation.kaggle_data import create_sample_manifest
        manifest = create_sample_manifest(tmp_path, n_per_class=4)
        with open(manifest, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 12  # 4 × 3 classes
        labels = {r["label"] for r in rows}
        assert labels == {"GLI", "MEN", "MET"}
