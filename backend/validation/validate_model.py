"""
ML 모델 검증 스크립트

사용법:
    python validate_model.py --data_dir /path/to/labeled_dataset [--output results.json]

데이터 디렉토리 구조 (두 가지 형식 모두 지원):
    형식 A — 라벨 서브폴더 방식 (Kaggle BraTS 스타일):
        data_dir/
        ├── GLI/
        │   ├── subject_001/
        │   │   └── subject_001-seg.nii.gz
        │   └── subject_002/
        │       └── subject_002-seg.nii.gz
        ├── MEN/
        │   └── ...
        └── MET/
            └── ...

    형식 B — CSV 매니페스트 방식:
        data_dir/
        ├── manifest.csv   (columns: subject_id, label, seg_path)
        └── cases/
            ├── subject_001-seg.nii.gz
            └── ...

출력 메트릭:
    - Accuracy, Macro Precision / Recall / F1
    - 클래스별 Precision / Recall / F1
    - Confusion Matrix
    - ROC-AUC (OvR)
    - 각 케이스 예측 결과 (CSV 저장 옵션)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict


@dataclass
class ValidationResult:
    subject_id: str
    true_label: str
    predicted_label: str
    confidence: float
    gli_prob: float
    men_prob: float
    met_prob: float
    correct: bool = field(init=False)
    elapsed_sec: float = 0.0

    def __post_init__(self):
        self.correct = self.true_label == self.predicted_label


def _find_seg_file(subject_dir: Path) -> Path | None:
    """subject 디렉토리에서 seg NIfTI 파일을 찾는다."""
    patterns = ["*-seg.nii.gz", "*seg*.nii.gz", "*.nii.gz"]
    for pat in patterns:
        found = list(subject_dir.glob(pat))
        if found:
            return found[0]
    return None


def _discover_cases_from_subdirs(data_dir: Path) -> list[tuple[str, str, Path]]:
    """
    형식 A: GLI/MEN/MET 서브폴더에서 케이스 목록을 수집한다.
    반환: [(subject_id, true_label, seg_path), ...]
    """
    cases = []
    for label in ("GLI", "MEN", "MET"):
        label_dir = data_dir / label
        if not label_dir.exists():
            continue
        for subject_dir in sorted(label_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            seg = _find_seg_file(subject_dir)
            if seg:
                cases.append((subject_dir.name, label, seg))
    return cases


def _discover_cases_from_manifest(data_dir: Path) -> list[tuple[str, str, Path]]:
    """
    형식 B: manifest.csv에서 케이스 목록을 읽는다.
    필수 컬럼: subject_id, label, seg_path
    """
    import csv
    manifest = data_dir / "manifest.csv"
    if not manifest.exists():
        return []

    cases = []
    with open(manifest, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seg_path = Path(row["seg_path"])
            if not seg_path.is_absolute():
                seg_path = data_dir / seg_path
            if seg_path.exists():
                cases.append((row["subject_id"], row["label"].upper(), seg_path))
    return cases


def compute_metrics(results: list[ValidationResult]) -> dict:
    """
    분류 성능 메트릭을 계산한다.
    scikit-learn 없이도 동작하지만, 있으면 AUC도 계산한다.
    """
    from collections import defaultdict

    classes = ["GLI", "MEN", "MET"]
    n = len(results)
    if n == 0:
        return {"error": "결과 없음"}

    # Confusion matrix 계산
    cm: dict[str, dict[str, int]] = {
        t: {p: 0 for p in classes} for t in classes
    }
    for r in results:
        if r.true_label in cm and r.predicted_label in classes:
            cm[r.true_label][r.predicted_label] += 1

    # 클래스별 TP / FP / FN
    per_class: dict[str, dict] = {}
    for cls in classes:
        tp = cm[cls][cls]
        fp = sum(cm[t][cls] for t in classes if t != cls)
        fn = sum(cm[cls][p] for p in classes if p != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        per_class[cls] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }

    accuracy = sum(r.correct for r in results) / n
    macro_precision = sum(v["precision"] for v in per_class.values()) / len(classes)
    macro_recall    = sum(v["recall"]    for v in per_class.values()) / len(classes)
    macro_f1        = sum(v["f1"]        for v in per_class.values()) / len(classes)

    metrics = {
        "n_cases": n,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": classes,
            "matrix": [[cm[t][p] for p in classes] for t in classes],
        },
    }

    # scikit-learn AUC (선택적)
    try:
        from sklearn.metrics import roc_auc_score
        import numpy as np

        prob_map = {"GLI": "gli_prob", "MEN": "men_prob", "MET": "met_prob"}
        y_true = [classes.index(r.true_label) for r in results]
        y_score = [
            [getattr(r, prob_map[c]) for c in classes] for r in results
        ]
        auc = roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
        metrics["roc_auc_macro"] = round(float(auc), 4)
    except Exception:
        pass  # scikit-learn 없거나 클래스 수 부족 시 생략

    return metrics


def _mock_predict(subject_id: str, seg_path, true_label: str) -> dict:
    """
    dry_run 모드용 모의 예측기 — 실제 ML 없이 프레임워크 동작을 검증한다.
    80% 확률로 올바른 클래스를 반환해 현실적인 성능 지표를 시뮬레이션한다.
    """
    import random
    classes = ["GLI", "MEN", "MET"]
    seed = int(hashlib.sha256(subject_id.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)

    if rng.random() < 0.80:
        predicted = true_label
    else:
        predicted = rng.choice([c for c in classes if c != true_label])

    correct_idx = classes.index(predicted)
    base_probs = [0.05, 0.05, 0.05]
    base_probs[correct_idx] = 0.75
    total = sum(base_probs) + rng.random() * 0.1
    probs = [p / total for p in base_probs]

    return {
        "prediction": predicted,
        "confidence": probs[correct_idx],
        "gli_prob": probs[0],
        "men_prob": probs[1],
        "met_prob": probs[2],
    }


def run_validation(
    data_dir: str | Path,
    *,
    max_cases: int | None = None,
    verbose: bool = True,
    dry_run: bool = False,
) -> dict:
    """
    검증 파이프라인 실행 진입점.

    Args:
        data_dir: 라벨된 데이터 디렉토리
        max_cases: 최대 케이스 수 (None이면 전체)
        verbose: 진행 상황 출력 여부

    Returns:
        {
            "metrics": {...},
            "results": [{subject_id, true_label, predicted_label, ...}, ...],
            "summary": str,
        }
    """
    # sys.path에 backend 루트 추가 (스크립트 직접 실행 시)
    _backend_root = str(Path(__file__).resolve().parents[1])
    if _backend_root not in sys.path:
        sys.path.insert(0, _backend_root)

    if not dry_run:
        from pipeline.predict import run_prediction, load_classifier

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"데이터 디렉토리 없음: {data_dir}")

    # 케이스 수집
    cases = _discover_cases_from_subdirs(data_dir)
    if not cases:
        cases = _discover_cases_from_manifest(data_dir)
    if not cases:
        raise ValueError(
            f"유효한 케이스를 찾을 수 없습니다: {data_dir}\n"
            "디렉토리 구조: GLI/MEN/MET 서브폴더 또는 manifest.csv 필요"
        )

    if max_cases:
        cases = cases[:max_cases]

    if not dry_run:
        load_classifier()

    results: list[ValidationResult] = []
    for idx, (subject_id, true_label, seg_path) in enumerate(cases, 1):
        if verbose:
            print(f"[{idx}/{len(cases)}] {subject_id} (true={true_label}) ... ", end="", flush=True)

        t0 = time.perf_counter()
        try:
            if dry_run:
                pred = _mock_predict(subject_id, seg_path, true_label)
            else:
                pred = run_prediction(subject_id=subject_id, seg_nii_path=seg_path)
            elapsed = time.perf_counter() - t0
            result = ValidationResult(
                subject_id=subject_id,
                true_label=true_label,
                predicted_label=pred["prediction"],
                confidence=pred["confidence"],
                gli_prob=pred.get("gli_prob", 0.0),
                men_prob=pred.get("men_prob", 0.0),
                met_prob=pred.get("met_prob", 0.0),
                elapsed_sec=round(elapsed, 2),
            )
            results.append(result)
            if verbose:
                mark = "✅" if result.correct else "❌"
                print(f"{mark} → {result.predicted_label} ({result.confidence:.1%})")
        except Exception as e:
            elapsed = time.perf_counter() - t0
            if verbose:
                print(f"⚠️  오류: {e}")

    metrics = compute_metrics(results)

    # 요약 텍스트
    summary_lines = [
        f"\n{'='*55}",
        f"  ML 모델 검증 결과 (n={metrics.get('n_cases', 0)})",
        f"{'='*55}",
        f"  Accuracy           : {metrics.get('accuracy', 0):.1%}",
        f"  Macro Precision    : {metrics.get('macro_precision', 0):.1%}",
        f"  Macro Recall       : {metrics.get('macro_recall', 0):.1%}",
        f"  Macro F1           : {metrics.get('macro_f1', 0):.1%}",
    ]
    if "roc_auc_macro" in metrics:
        summary_lines.append(f"  ROC-AUC (macro OvR): {metrics['roc_auc_macro']:.4f}")
    summary_lines.append(f"{'='*55}")
    summary_lines.append("  클래스별 성능:")
    for cls, m in metrics.get("per_class", {}).items():
        summary_lines.append(
            f"    {cls}: P={m['precision']:.1%}  R={m['recall']:.1%}  F1={m['f1']:.1%}  (n={m['support']})"
        )
    if "confusion_matrix" in metrics:
        cm = metrics["confusion_matrix"]
        labels = cm["labels"]
        summary_lines.append(f"\n  혼동 행렬 (행=실제, 열=예측):")
        header = "        " + "  ".join(f"{l:>5}" for l in labels)
        summary_lines.append(header)
        for i, row in enumerate(cm["matrix"]):
            summary_lines.append(
                f"  {labels[i]:>5}   " + "  ".join(f"{v:>5}" for v in row)
            )
    summary_lines.append(f"{'='*55}\n")
    summary = "\n".join(summary_lines)

    if verbose:
        print(summary)

    return {
        "metrics": metrics,
        "results": [asdict(r) for r in results],
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Brain-tumor-diagnosis RF 모델 검증",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--data_dir", required=True, help="라벨된 데이터 디렉토리 경로")
    parser.add_argument("--output", default=None, help="결과 JSON 저장 경로 (선택)")
    parser.add_argument("--max_cases", type=int, default=None, help="최대 케이스 수 (테스트용)")
    parser.add_argument("--csv", default=None, help="케이스별 결과 CSV 저장 경로 (선택)")
    args = parser.parse_args()

    report = run_validation(
        data_dir=args.data_dir,
        max_cases=args.max_cases,
        verbose=True,
    )

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(
            json.dumps(report["metrics"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"메트릭 저장 완료: {out_path}")

    if args.csv:
        import csv as csv_mod
        csv_path = Path(args.csv)
        fieldnames = [
            "subject_id", "true_label", "predicted_label",
            "correct", "confidence", "gli_prob", "men_prob", "met_prob", "elapsed_sec",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv_mod.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report["results"])
        print(f"케이스별 결과 저장 완료: {csv_path}")


if __name__ == "__main__":
    main()
