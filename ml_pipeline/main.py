"""
Brain Tumor 3-Class Discrimination System
실행 진입점

사용법:
  # 1. 전처리
  python main.py --step preprocess

  # 2. 3종 추론 (Docker 필요)
  python main.py --step infer --subject BraTS-GLI-00000-000

  # 3. 특징 추출 (RF/MLP 경로에만 필요)
  python main.py --step extract

  # 4-A. RF/MLP 분류기 학습
  python main.py --step train

  # 4-B. 3D CNN 학습 (T1c 패치, 세그멘테이션 불필요)
  python main.py --step train --classifier cnn
  #   또는 전용 스크립트 사용:
  python train_cnn.py [--epochs 50] [--patch 64] [--dry-run]

  # 5. 단일 피험자 예측
  python main.py --step predict --subject BraTS-GLI-00000-000
"""
import argparse
from pathlib import Path
from loguru import logger

from src.utils.config import load_config


def step_preprocess(config: dict):
    from src.preprocessing.preprocess import preprocess_all
    logger.info("=== STEP: 전처리 시작 ===")
    preprocess_all(config)
    logger.info("=== 전처리 완료 ===")


def step_infer(config: dict, subject_id: str | None = None):
    from src.inference.brats_infer import run_all_types, InferenceInput
    logger.info("=== STEP: 추론 시작 ===")

    processed_dir = Path(config["data"]["processed"])
    output_dir = Path(config["inference"]["output_dir"])

    # 피험자 목록 결정
    if subject_id:
        subjects = []
        for tumor_type in ["GLI", "MEN", "MET"]:
            candidate = processed_dir / tumor_type / subject_id
            if candidate.exists():
                subjects.append((tumor_type, candidate))
    else:
        subjects = [
            (d.parent.name, d)
            for tumor_type in ["GLI", "MEN", "MET"]
            for d in (processed_dir / tumor_type).iterdir()
            if d.is_dir()
        ]

    for tumor_type, subj_dir in subjects:
        sid = subj_dir.name
        inputs = InferenceInput(
            t1c=subj_dir / f"{sid}-t1c.nii.gz",
            t1n=subj_dir / f"{sid}-t1n.nii.gz",
            t2f=subj_dir / f"{sid}-t2f.nii.gz",
            t2w=subj_dir / f"{sid}-t2w.nii.gz",
        )
        run_all_types(
            subject_id=sid,
            inputs=inputs,
            config=config,
            output_base=output_dir,
        )

    logger.info("=== 추론 완료 ===")


def step_extract(config: dict):
    import pandas as pd
    from src.classifier.feature_extractor import build_feature_vector
    logger.info("=== STEP: 특징 추출 시작 ===")

    seg_dir = Path(config["inference"]["output_dir"])
    out_dir = Path(config["features"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    # outputs/segmentation/GLI/ 에서 subject 목록 수집 후 ID prefix로 레이블 결정
    gli_seg_dir = seg_dir / "GLI"
    if not gli_seg_dir.exists():
        logger.error("outputs/segmentation/GLI/ 폴더 없음")
        return

    label_prefix = {"GLI": "BraTS-GLI", "MEN": "BraTS-MEN", "MET": "BraTS-MET"}

    for seg_file in sorted(gli_seg_dir.glob("*.nii.gz")):
        sid = seg_file.stem.replace(".nii", "")

        # subject ID prefix로 true_label 결정
        true_label = None
        for label, prefix in label_prefix.items():
            if sid.startswith(prefix):
                true_label = label
                break
        if true_label is None:
            logger.warning(f"레이블 결정 불가 (prefix 불일치): {sid}")
            continue

        seg_paths = {
            "GLI": seg_dir / "GLI" / f"{sid}.nii.gz",
            "MEN": seg_dir / "MEN" / f"{sid}.nii.gz",
            "MET": seg_dir / "MET" / f"{sid}.nii.gz",
        }
        feats = build_feature_vector(seg_paths)
        feats["subject_id"] = sid
        feats["true_label"] = true_label
        records.append(feats)

    df = pd.DataFrame(records)
    out_path = out_dir / "features.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"특징 저장 완료: {out_path} ({len(df)}개 샘플)")


def step_train(config: dict):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from src.classifier.meta_classifier import TumorTypeClassifier
    logger.info("=== STEP: 분류기 학습 시작 (RF/MLP) ===")

    feat_path = Path(config["features"]["output_dir"]) / "features.csv"
    df = pd.read_csv(feat_path)

    feature_cols = [c for c in df.columns if c not in ["subject_id", "true_label"]]
    X = df[feature_cols]
    y = df["true_label"].tolist()

    clf_cfg = config["classifier"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=clf_cfg["test_split"] + clf_cfg["val_split"],
        stratify=y,
        random_state=42,
    )

    clf = TumorTypeClassifier(config)
    clf.fit(X_train, y_train)
    clf.evaluate(X_test, y_test)
    clf.save()

    if config["classifier"].get("type", "random_forest") != "cnn":
        try:
            imp = clf.feature_importance()
            logger.info(f"\n특징 중요도 Top 10:\n{imp.head(10)}")
        except Exception:
            pass


def step_train_cnn(config: dict, epochs: int | None = None, patch: int | None = None):
    """T1c 패치 End-to-End 3D CNN 학습 (train_cnn.py 호출)"""
    from train_cnn import train
    from pathlib import Path as _Path

    cnn_cfg = config["classifier"].get("cnn", {})
    patch_n = patch or cnn_cfg.get("patch_size", [64, 64, 64])[0]

    train(
        processed_dir=_Path(config["data"]["processed"]),
        patch_size=(patch_n, patch_n, patch_n),
        epochs=epochs or cnn_cfg.get("epochs", 50),
        lr=cnn_cfg.get("lr", 1e-3),
        batch_size=cnn_cfg.get("batch_size", 4),
        dropout=cnn_cfg.get("dropout", 0.5),
        test_ratio=config["classifier"].get("test_split", 0.15),
        val_ratio=config["classifier"].get("val_split", 0.15),
        save_path=_Path(cnn_cfg.get("model_save_path", "models/weights/cnn3d_classifier.pkl")),
        eval_out_dir=_Path(config["classifier"].get("output_dir", "outputs/predictions")),
    )


def step_predict(config: dict, subject_id: str):
    import pandas as pd
    from src.classifier.meta_classifier import TumorTypeClassifier
    from src.classifier.feature_extractor import build_feature_vector
    logger.info(f"=== STEP: 예측 ({subject_id}) ===")

    seg_dir = Path(config["inference"]["output_dir"])
    seg_paths = {
        t: seg_dir / t / f"{subject_id}.nii.gz"
        for t in ["GLI", "MEN", "MET"]
    }

    feats = build_feature_vector(seg_paths)
    X = pd.DataFrame([feats])

    clf = TumorTypeClassifier.load(config["classifier"]["model_save_path"])
    pred = clf.predict(X)[0]
    proba = clf.predict_proba(X)

    logger.info(f"예측 결과: {pred}")
    logger.info(f"확률:\n{proba.to_string()}")
    return pred, proba


def main():
    parser = argparse.ArgumentParser(description="Brain Tumor 3-Class Discrimination")
    parser.add_argument("--step", required=True,
                        choices=["preprocess", "infer", "extract", "train", "predict"])
    parser.add_argument("--subject", default=None, help="단일 피험자 ID")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--classifier", default=None,
        choices=["rf", "mlp", "cnn"],
        help="학습할 분류기 타입 (--step train 에서만 사용). 기본: config 설정 따름"
    )
    parser.add_argument("--epochs", type=int, default=None, help="에포크 수 (--classifier cnn 전용)")
    parser.add_argument("--patch",  type=int, default=None, help="패치 크기 px (--classifier cnn 전용)")
    args = parser.parse_args()

    config = load_config(args.config)

    # --classifier CLI 인수가 있으면 config 오버라이드
    if args.classifier:
        config["classifier"]["type"] = args.classifier

    if args.step == "preprocess":
        step_preprocess(config)
    elif args.step == "infer":
        step_infer(config, args.subject)
    elif args.step == "extract":
        step_extract(config)
    elif args.step == "train":
        if config["classifier"].get("type") == "cnn":
            step_train_cnn(config, epochs=args.epochs, patch=args.patch)
        else:
            step_train(config)
    elif args.step == "predict":
        if not args.subject:
            raise ValueError("--subject 필요")
        step_predict(config, args.subject)


if __name__ == "__main__":
    main()
