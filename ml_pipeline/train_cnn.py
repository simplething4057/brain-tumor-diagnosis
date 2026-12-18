"""
T1c 패치 End-to-End 3D CNN 학습 스크립트
==========================================

사용법:
  # 기본 (data/processed/ 에서 T1c + seg 자동 탐색)
  python train_cnn.py

  # 커스텀 데이터 경로 / 에포크 / 패치 크기
  python train_cnn.py --data-dir data/processed --epochs 100 --patch 96

  # dry-run (패치 추출만 확인, 학습 없음)
  python train_cnn.py --dry-run

출력:
  models/weights/cnn3d_classifier.pkl     ← 추론 서버 로드 경로
  outputs/predictions/cnn3d_eval.json     ← 평가 결과 (accuracy, report)
  outputs/predictions/cnn3d_learning_curve.png  ← 학습 곡선 (matplotlib 필요)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from loguru import logger
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit


# ── 경로 ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config
from src.classifier.cnn3d_classifier import (
    _TorchCNN3D,
    build_patch_dataset,
    LABEL_MAP,
    INV_LABEL,
    PATCH_SIZE,
)


# ── 데이터 탐색 ───────────────────────────────────────────────────────────────

def _discover_subjects(processed_dir: Path) -> tuple[list[Path], list[str]]:
    """
    data/processed/{GLI,MEN,MET}/ 하위 피험자 디렉터리와 레이블 반환.

    각 피험자 디렉터리:
      processed/GLI/BraTS-GLI-00000-000/
        BraTS-GLI-00000-000-t1c.nii.gz
        BraTS-GLI-00000-000-seg.nii.gz
        ...
    """
    subject_dirs, labels = [], []
    for tumor_type in ["GLI", "MEN", "MET"]:
        type_dir = processed_dir / tumor_type
        if not type_dir.exists():
            logger.warning(f"데이터 없음: {type_dir}")
            continue
        for subj_dir in sorted(type_dir.iterdir()):
            if not subj_dir.is_dir():
                continue
            # T1c 파일이 있어야 CNN 학습 가능
            t1c = (
                list(subj_dir.glob("*t1c*.nii.gz")) +
                list(subj_dir.glob("*t1c*.nii"))
            )
            if not t1c:
                logger.debug(f"T1c 없음 — 건너뜀: {subj_dir.name}")
                continue
            subject_dirs.append(subj_dir)
            labels.append(tumor_type)

    logger.info(
        f"발견된 피험자: {len(subject_dirs)}개  "
        f"(GLI:{labels.count('GLI')} MEN:{labels.count('MEN')} MET:{labels.count('MET')})"
    )
    return subject_dirs, labels


# ── 학습 / 평가 ───────────────────────────────────────────────────────────────

def train(
    processed_dir: Path,
    patch_size: tuple,
    epochs: int,
    lr: float,
    batch_size: int,
    dropout: float,
    test_ratio: float,
    val_ratio: float,
    save_path: Path,
    eval_out_dir: Path,
    dry_run: bool = False,
) -> None:
    # 1. 피험자 탐색 ──────────────────────────────────────────────────────────
    subject_dirs, labels = _discover_subjects(processed_dir)
    if len(subject_dirs) == 0:
        logger.error(
            "학습 가능한 피험자가 없습니다.\n"
            f"  경로 확인: {processed_dir}\n"
            "  각 피험자 폴더에 *t1c*.nii.gz 파일이 있어야 합니다."
        )
        return

    # 2. 패치 추출 ────────────────────────────────────────────────────────────
    logger.info(f"패치 추출 시작 (크기={patch_size}) ...")
    t0 = time.time()
    patches, y = build_patch_dataset(
        subject_dirs=subject_dirs,
        labels=labels,
        t1c_key="t1c",
        seg_key="seg",
        patch_size=patch_size,
    )
    logger.info(
        f"패치 추출 완료: {len(y)}개 ({time.time()-t0:.1f}s)  "
        f"배열 shape={patches.shape}  "
        f"메모리≈{patches.nbytes / 1e6:.0f} MB"
    )

    if dry_run:
        logger.info("[dry-run] 패치 추출만 확인. 학습을 건너뜁니다.")
        return

    # 3. Train / Val / Test 분할 ──────────────────────────────────────────────
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=test_ratio + val_ratio, random_state=42
    )
    train_idx, tmp_idx = next(sss.split(patches, y))

    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_ratio / (test_ratio + val_ratio),
        random_state=42,
    )
    val_idx, test_idx = next(sss2.split(patches[tmp_idx], y[tmp_idx]))
    val_idx = tmp_idx[val_idx]
    test_idx = tmp_idx[test_idx]

    X_train, y_train = patches[train_idx], y[train_idx]
    X_val,   y_val   = patches[val_idx],   y[val_idx]
    X_test,  y_test  = patches[test_idx],  y[test_idx]

    logger.info(
        f"분할 완료 — train:{len(y_train)}  val:{len(y_val)}  test:{len(y_test)}"
    )

    # 4. 모델 학습 ─────────────────────────────────────────────────────────────
    model = _TorchCNN3D(
        patch_size=patch_size,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        dropout=dropout,
    )

    logger.info("=== CNN 학습 시작 ===")
    t_train = time.time()

    # Validation loss 추적 (학습 중 과적합 모니터링)
    best_val_acc = 0.0
    train_losses, val_accs = [], []

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = model._device_torch()
    net = model._build_net().to(device)
    model._net = net

    counts = np.bincount(y_train, minlength=3).astype(float)
    counts = np.where(counts == 0, 1.0, counts)
    w = torch.tensor(1.0 / counts / (1.0 / counts).sum() * 3, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    X_v  = torch.tensor(X_val,   dtype=torch.float32).to(device)

    best_state = None
    for epoch in range(epochs):
        net.train()
        idx = np.random.permutation(len(X_tr))
        epoch_loss = 0.0
        for start in range(0, len(idx), batch_size):
            batch = idx[start : start + batch_size]
            xb = X_tr[batch].to(device)
            yb = y_tr[batch].to(device)
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        # Validation accuracy
        net.eval()
        with torch.no_grad():
            val_proba = F.softmax(net(X_v), dim=1).cpu().numpy()
        val_pred = val_proba.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()

        avg_loss = epoch_loss / max(len(X_tr) // batch_size, 1)
        train_losses.append(avg_loss)
        val_accs.append(float(val_acc))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(
                f"  Epoch {epoch+1:3d}/{epochs} "
                f"loss={avg_loss:.4f}  val_acc={val_acc:.3f}"
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

    # 최고 val_acc 체크포인트 복원
    if best_state:
        net.load_state_dict(best_state)
        logger.info(f"Best val_acc={best_val_acc:.3f} 모델로 복원")

    net.eval()
    model._net = net
    elapsed = time.time() - t_train
    logger.info(f"=== 학습 완료 ({elapsed/60:.1f}분) ===")

    # 5. Test 세트 평가 ────────────────────────────────────────────────────────
    with torch.no_grad():
        test_proba = F.softmax(
            net(torch.tensor(X_test, dtype=torch.float32).to(device)), dim=1
        ).cpu().numpy()

    test_pred = test_proba.argmax(axis=1)
    y_test_labels = [INV_LABEL[i] for i in y_test]
    pred_labels   = [INV_LABEL[i] for i in test_pred]

    report = classification_report(y_test_labels, pred_labels, output_dict=True)
    cm     = confusion_matrix(y_test_labels, pred_labels, labels=["GLI", "MEN", "MET"])
    test_acc = (test_pred == y_test).mean()

    logger.info(
        f"\n{classification_report(y_test_labels, pred_labels)}"
        f"\nConfusion Matrix:\n{cm}"
        f"\nTest Accuracy: {test_acc:.4f}"
    )

    # 6. 모델 저장 ─────────────────────────────────────────────────────────────
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"모델 저장 완료: {save_path}")

    # 7. 평가 결과 JSON 저장 ───────────────────────────────────────────────────
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    eval_result = {
        "test_accuracy": float(test_acc),
        "best_val_accuracy": float(best_val_acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "config": {
            "patch_size": list(patch_size),
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "dropout": dropout,
            "n_train": int(len(y_train)),
            "n_val":   int(len(y_val)),
            "n_test":  int(len(y_test)),
        },
    }
    eval_path = eval_out_dir / "cnn3d_eval.json"
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, ensure_ascii=False, indent=2)
    logger.info(f"평가 결과 저장: {eval_path}")

    # 8. 학습 곡선 (선택) ──────────────────────────────────────────────────────
    _save_learning_curve(train_losses, val_accs, eval_out_dir / "cnn3d_learning_curve.png")


def _save_learning_curve(losses: list, val_accs: list, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(losses); ax1.set_title("Train Loss"); ax1.set_xlabel("Epoch")
        ax2.plot(val_accs, color="orange"); ax2.set_title("Val Accuracy"); ax2.set_xlabel("Epoch")
        plt.tight_layout()
        plt.savefig(out_path, dpi=100)
        plt.close()
        logger.info(f"학습 곡선 저장: {out_path}")
    except ImportError:
        logger.info("matplotlib 미설치 — 학습 곡선 건너뜀")


# ── CLI 진입점 ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="T1c 패치 End-to-End 3D CNN 학습",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="configs/config.yaml",
        help="설정 파일 경로"
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="처리된 데이터 루트 (기본: config의 data.processed)"
    )
    parser.add_argument(
        "--patch", type=int, default=None,
        help="패치 크기 (px, 세 축 동일). 기본: config 또는 64"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="학습 에포크 수"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="배치 크기 (GPU 메모리에 따라 조절)"
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="학습률 (Adam)"
    )
    parser.add_argument(
        "--dropout", type=float, default=None,
        help="Dropout 비율"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="패치 추출만 테스트하고 학습은 수행하지 않음"
    )
    args = parser.parse_args()

    # 설정 로드
    config = load_config(args.config)
    cnn_cfg = config["classifier"].get("cnn", {})

    # CLI 인수 > config > 기본값 우선순위
    patch_n   = args.patch      or cnn_cfg.get("patch_size", [64, 64, 64])[0]
    epochs    = args.epochs     or cnn_cfg.get("epochs", 50)
    batch_sz  = args.batch_size or cnn_cfg.get("batch_size", 4)
    lr        = args.lr         or cnn_cfg.get("lr", 1e-3)
    dropout   = args.dropout    or cnn_cfg.get("dropout", 0.5)
    patch_size = (patch_n, patch_n, patch_n)

    processed_dir = Path(args.data_dir or config["data"]["processed"])
    save_path     = Path(cnn_cfg.get("model_save_path", "models/weights/cnn3d_classifier.pkl"))
    eval_out_dir  = Path(config["classifier"].get("output_dir", "outputs/predictions"))
    test_ratio    = config["classifier"].get("test_split",  0.15)
    val_ratio     = config["classifier"].get("val_split",   0.15)

    logger.info(
        f"=== 3D CNN 학습 설정 ===\n"
        f"  데이터    : {processed_dir}\n"
        f"  패치 크기 : {patch_size}\n"
        f"  Epochs    : {epochs}\n"
        f"  Batch     : {batch_sz}\n"
        f"  LR        : {lr}\n"
        f"  Dropout   : {dropout}\n"
        f"  저장 경로 : {save_path}\n"
    )

    train(
        processed_dir=processed_dir,
        patch_size=patch_size,
        epochs=epochs,
        lr=lr,
        batch_size=batch_sz,
        dropout=dropout,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        save_path=save_path,
        eval_out_dir=eval_out_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
