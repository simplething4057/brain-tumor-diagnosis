"""
예측 파이프라인:
  CLASSIFIER_TYPE=cnn (기본): T1c 패치 → 3D CNN → GLI/MEN/MET
  CLASSIFIER_TYPE=rf/mlp:    seg → feature_extractor (21특징) → RF/MLP
  no-seg 모드: SegResNet → (실패 시) BraTS Docker → RF
"""
import sys
import shutil
import pickle
import pathlib
import uuid
from pathlib import Path


class _CrossPlatformUnpickler(pickle.Unpickler):
    """
    Windows → Linux pickle 호환 처리:
    - WindowsPath → PurePosixPath
    - TumorTypeClassifier: 저장 당시 모듈(__main__, __mp_main__ 등)에 관계없이
      항상 src.classifier.meta_classifier 에서 로드
    """
    def find_class(self, module, name):
        if module == "pathlib" and name == "WindowsPath":
            return pathlib.PurePosixPath
        if name == "TumorTypeClassifier":
            from src.classifier.meta_classifier import TumorTypeClassifier
            return TumorTypeClassifier
        # Kaggle __main__ 에서 저장된 CNN3D 클래스 → ml_pipeline 모듈로 리디렉션
        if name == "TumorCNN3D":
            from src.classifier.cnn3d_classifier import TumorCNN3D
            return TumorCNN3D
        if name == "_TorchCNN3DWrapper":
            from src.classifier.cnn3d_classifier import _TorchCNN3DWrapper
            return _TorchCNN3DWrapper
        return super().find_class(module, name)

import numpy as np
import pandas as pd
from loguru import logger

from core.config import settings

# ML 파이프라인 경로를 모듈 로드 시점에 sys.path에 추가
_ml_root = str(settings.ml_path)
if _ml_root not in sys.path:
    sys.path.insert(0, _ml_root)
    logger.info(f"ML 파이프라인 경로 등록: {_ml_root}")

CLASSES = ["GLI", "MEN", "MET"]
FEAT_COLS = [
    f"{c.lower()}_{f}"
    for c in CLASSES
    for f in [
        "total_voxels", "total_volume_mm3", "et_ratio", "edema_ratio",
        "core_ratio", "lesion_count", "has_tumor"
    ]
]


def load_classifier():
    """RF 모델 로드 (싱글턴 패턴)"""
    if not hasattr(load_classifier, "_model"):
        path = settings.model_path
        if not path.exists():
            raise FileNotFoundError(f"모델 파일 없음: {path}")
        with open(path, "rb") as f:
            load_classifier._model = _CrossPlatformUnpickler(f).load()
        logger.info(f"RF 모델 로드 완료: {path}")
    return load_classifier._model


def run_prediction(
    subject_id: str,
    seg_nii_path: Path,
) -> dict:
    """
    Args:
        subject_id: 고유 식별자 (UUID)
        seg_nii_path: 업로드된 seg .nii 파일 경로

    Returns:
        {
            subject_id, prediction, confidence,
            gli_prob, men_prob, met_prob, features
        }
    """
    from src.classifier.feature_extractor import build_feature_vector  # noqa: E402

    clf = load_classifier()

    # seg를 GLI/MEN/MET 폴더에 복사 (feature_extractor 입력 구조 맞춤)
    # 원본 확장자 보존: .nii.gz 파일을 .nii로 저장하면 nibabel이 타입 감지 실패
    seg_nii_path = Path(seg_nii_path)
    src_name = seg_nii_path.name
    if src_name.endswith(".nii.gz"):
        seg_ext = ".nii.gz"
    else:
        seg_ext = ".nii"

    seg_paths = {}
    for cls in CLASSES:
        out_dir = settings.seg_output_path / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / f"{subject_id}{seg_ext}"
        shutil.copy2(seg_nii_path, dst)
        seg_paths[cls] = dst

    # 특징 추출
    feats = build_feature_vector(seg_paths)
    X = pd.DataFrame([feats])[FEAT_COLS]

    # 예측
    y_pred_enc = clf.model.predict(X.values)[0]
    proba = clf.model.predict_proba(X.values)[0]

    label_map = {0: "GLI", 1: "MEN", 2: "MET"}
    prediction = label_map[y_pred_enc]
    confidence = float(proba[y_pred_enc])

    result = {
        "subject_id": subject_id,
        "prediction": prediction,
        "confidence": confidence,
        "gli_prob": float(proba[0]),
        "men_prob": float(proba[1]),
        "met_prob": float(proba[2]),
        "features": feats,
    }
    logger.info(f"[{subject_id}] → {prediction} (conf={confidence:.3f})")
    return result


def run_prediction_hybrid(
    subject_id: str,
    seg_nii_path: Path,
    mri_paths: dict,
) -> dict:
    """
    seg + MRI 채널이 함께 업로드된 경우의 최고 정확도 모드.
      - GLI: 업로드된 seg 직접 사용 (BraTS 표준 레이블 가정: 1=NCR, 2=ED, 3=ET)
      - MEN, MET: BraTS Docker로 각 타입 전용 세그멘테이션 수행

    BraTS Docker 실패 시 run_prediction(순수 seg) 으로 자동 fallback.
    """
    from src.classifier.feature_extractor import build_feature_vector  # noqa: E402

    clf = load_classifier()
    out_dir = settings.upload_path / subject_id

    seg_nii_path = Path(seg_nii_path)
    seg_ext = ".nii.gz" if seg_nii_path.name.endswith(".nii.gz") else ".nii"

    # GLI seg: 업로드된 파일 직접 사용
    gli_dir = settings.seg_output_path / "GLI"
    gli_dir.mkdir(parents=True, exist_ok=True)
    gli_seg = gli_dir / f"{subject_id}{seg_ext}"
    shutil.copy2(seg_nii_path, gli_seg)

    # MRI 모달리티 보완 (누락 채널 → 존재하는 채널로 대체)
    t1c = mri_paths.get("t1c") or mri_paths.get("t1n")
    t1n = mri_paths.get("t1n") or mri_paths.get("t1c")
    t2f = mri_paths.get("t2f") or mri_paths.get("t2w")
    t2w = mri_paths.get("t2w") or mri_paths.get("t2f")

    if not (t1c and t2f):
        logger.warning(f"[{subject_id}] MRI 채널 부족 — seg 단독 모드로 fallback")
        return run_prediction(subject_id, seg_nii_path)

    try:
        from src.inference.brats_infer import InferenceInput, run_selected_types  # noqa: E402

        inputs = InferenceInput(t1c=t1c, t1n=t1n, t2f=t2f, t2w=t2w)
        infer_config = {
            "inference": {
                "cuda_devices": "",
                "MEN": {"algorithm": "BraTS23_1"},
                "MET": {"algorithm": "BraTS23_1"},
            }
        }

        logger.info(f"[{subject_id}] hybrid: BraTS Docker MEN/MET 세그멘테이션 시작")
        men_met_segs = run_selected_types(
            subject_id=subject_id,
            inputs=inputs,
            config=infer_config,
            output_base=out_dir,
            types=["MEN", "MET"],
        )

        seg_paths = {
            "GLI": gli_seg,
            "MEN": men_met_segs.get("MEN"),
            "MET": men_met_segs.get("MET"),
        }

        feats = build_feature_vector(seg_paths)
        X = pd.DataFrame([feats])[FEAT_COLS]

        y_pred_enc = clf.model.predict(X.values)[0]
        proba = clf.model.predict_proba(X.values)[0]

        label_map = {0: "GLI", 1: "MEN", 2: "MET"}
        prediction = label_map[y_pred_enc]
        confidence = float(proba[y_pred_enc])

        logger.info(f"[{subject_id}] hybrid → {prediction} (conf={confidence:.3f})")
        return {
            "subject_id": subject_id,
            "prediction": prediction,
            "confidence": confidence,
            "gli_prob": float(proba[0]),
            "men_prob": float(proba[1]),
            "met_prob": float(proba[2]),
            "features": feats,
            "mode": "hybrid",
        }

    except Exception as e:
        logger.warning(f"[{subject_id}] BraTS Docker 실패 — seg 단독 모드로 fallback: {e}")
        return run_prediction(subject_id, seg_nii_path)


def run_prediction_cnn(
    subject_id: str,
    mri_paths: dict,
    seg_path: Path | None = None,
) -> dict:
    """
    T1c 패치 End-to-End 3D CNN 추론.

    세그멘테이션 없이 T1c MRI 볼륨에서 직접 종양 타입을 분류한다.
    seg_path를 넘기면 패치 중심 계산에만 사용하고 분류는 CNN이 수행한다.

    Args:
        subject_id: UUID
        mri_paths:  {"t1c": Path, ...}  — t1c 가 반드시 포함되어야 함
        seg_path:   옵션. 패치 중심 위치 계산용 (분류에는 미사용)

    Returns:
        {subject_id, prediction, confidence, gli_prob, men_prob, met_prob,
         features, mode}
    """
    t1c = mri_paths.get("t1c") or mri_paths.get("t1n")
    if t1c is None:
        raise ValueError("3D CNN 모드: t1c (또는 t1n) 파일이 필요합니다.")

    from src.classifier.cnn3d_classifier import extract_t1c_patch, INV_LABEL  # noqa: E402

    model_path = settings.cnn_model_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"3D CNN 가중치 없음: {model_path}\n"
            "ml_pipeline/main.py --classifier cnn 으로 학습 후 배포하세요."
        )

    with open(model_path, "rb") as f:
        cnn_model = _CrossPlatformUnpickler(f).load()

    logger.info(f"[{subject_id}] 3D CNN 추론 — T1c={Path(t1c).name}")
    patch = extract_t1c_patch(t1c, seg_path=seg_path)   # [1, H, W, D]
    patches = patch[np.newaxis]                           # [1, 1, H, W, D]

    proba = cnn_model.predict_proba(patches)[0]          # [3]
    pred_idx = int(np.argmax(proba))
    prediction = INV_LABEL[pred_idx]
    confidence = float(proba[pred_idx])

    # CNN 모드에서는 세그멘테이션 없으므로 패치 볼륨 통계로 대체
    flat = patch[0]  # [H, W, D]
    tumor_vox = int((flat > 0.5).sum())
    features = {
        f"{prediction.lower()}_total_voxels":     tumor_vox,
        f"{prediction.lower()}_total_volume_mm3": float(tumor_vox),
        f"{prediction.lower()}_et_ratio":         0.0,
        f"{prediction.lower()}_edema_ratio":      0.0,
        f"{prediction.lower()}_core_ratio":       0.0,
        f"{prediction.lower()}_lesion_count":     1,
        f"{prediction.lower()}_has_tumor":        int(tumor_vox > 0),
    }

    result = {
        "subject_id": subject_id,
        "prediction": prediction,
        "confidence": confidence,
        "gli_prob": float(proba[0]),
        "men_prob": float(proba[1]),
        "met_prob": float(proba[2]),
        "features": features,
        "mode": "cnn3d",
    }
    logger.info(f"[{subject_id}] CNN3D → {prediction} (conf={confidence:.3f})")
    return result


def run_prediction_no_seg(subject_id: str, mri_paths: dict) -> dict:
    """
    MRI 파일(t1c/t1n/t2f/t2w)만으로 예측.

    파이프라인 (우선순위 순):
        1. [SegResNet]  학습된 best_ucsf_segresnet.pth → 단일 seg → RF
        2. [BraTS Docker] 가중치 없거나 오류 시 fallback
           GLI/MEN/MET Docker 세그멘테이션 → 3개 seg → RF

    Args:
        subject_id: UUID 문자열
        mri_paths:  {"t1c": Path, "t1n": Path, "t2f": Path, "t2w": Path}
                    없는 모달리티는 있는 것으로 자동 대체.
    """
    from src.classifier.feature_extractor import build_feature_vector  # noqa: E402

    clf = load_classifier()
    out_dir = settings.upload_path / subject_id

    # ── 모달리티 대체 처리 ────────────────────────────────────────────────────
    t1c = mri_paths.get("t1c")
    t1n = mri_paths.get("t1n")
    t2f = mri_paths.get("t2f")
    t2w = mri_paths.get("t2w")

    if t1c is None and t1n is None:
        raise ValueError("t1c 또는 t1n 중 최소 하나가 필요합니다.")
    if t2f is None and t2w is None:
        raise ValueError("t2f 또는 t2w 중 최소 하나가 필요합니다.")

    t1c = t1c or t1n
    t1n = t1n or t1c
    t2f = t2f or t2w
    t2w = t2w or t2f

    resolved_paths = {"t1n": t1n, "t1c": t1c, "t2f": t2f, "t2w": t2w}

    # ── 1단계: SegResNet 추론 시도 ────────────────────────────────────────────
    try:
        from pipeline.segresnet_infer import run_segresnet_inference  # noqa: E402

        logger.info(f"[{subject_id}] SegResNet 추론 시작")
        seg_path = run_segresnet_inference(
            mri_paths=resolved_paths,
            subject_id=subject_id,
            output_dir=out_dir / "segresnet",
        )
        # 단일 seg → run_prediction 과 동일한 경로로 처리
        result = run_prediction(subject_id, seg_path)
        result["mode"] = "segresnet"
        # 3D 뷰어에서 색상 오버레이를 위해 upload_path에 seg 복사
        upload_seg = out_dir / "seg.nii.gz"
        shutil.copy2(seg_path, upload_seg)
        result["generated_seg"] = True
        return result

    except FileNotFoundError as e:
        logger.warning(f"[{subject_id}] SegResNet 가중치 없음 — BraTS Docker fallback: {e}")
    except Exception as e:
        logger.warning(f"[{subject_id}] SegResNet 실패 — BraTS Docker fallback: {e}")

    # ── 2단계: BraTS Docker fallback ─────────────────────────────────────────
    from src.inference.brats_infer import InferenceInput, run_all_types  # noqa: E402

    inputs = InferenceInput(t1c=t1c, t1n=t1n, t2f=t2f, t2w=t2w)
    infer_config = {
        "inference": {
            "cuda_devices": "",
            "GLI": {"algorithm": "BraTS23_1"},
            "MEN": {"algorithm": "BraTS23_1"},
            "MET": {"algorithm": "BraTS23_1"},
        }
    }

    logger.info(f"[{subject_id}] BraTS Docker 세그멘테이션 시작 — {list(mri_paths.keys())}")
    seg_paths = run_all_types(
        subject_id=subject_id,
        inputs=inputs,
        config=infer_config,
        output_base=out_dir,
    )

    failed = [cls for cls, path in seg_paths.items() if path is None]
    if failed:
        raise RuntimeError(f"세그멘테이션 실패: {failed}")

    feats = build_feature_vector(seg_paths)
    X = pd.DataFrame([feats])[FEAT_COLS]

    y_pred_enc = clf.model.predict(X.values)[0]
    proba = clf.model.predict_proba(X.values)[0]

    label_map = {0: "GLI", 1: "MEN", 2: "MET"}
    prediction = label_map[y_pred_enc]
    confidence = float(proba[y_pred_enc])

    logger.info(f"[{subject_id}] BraTS Docker → {prediction} (conf={confidence:.3f})")

    # 3D 뷰어 색상 오버레이를 위해 예측 클래스의 seg를 upload_path에 복사
    pred_seg = seg_paths.get(prediction)
    generated_seg = False
    if pred_seg and Path(pred_seg).exists():
        upload_seg = out_dir / "seg.nii.gz"
        shutil.copy2(pred_seg, upload_seg)
        generated_seg = True

    return {
        "subject_id": subject_id,
        "prediction": prediction,
        "confidence": confidence,
        "gli_prob": float(proba[0]),
        "men_prob": float(proba[1]),
        "met_prob": float(proba[2]),
        "features": feats,
        "mode": "brats_docker",
        "generated_seg": generated_seg,
    }
