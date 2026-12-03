"""
SegResNet 추론 모듈
학습된 UCSF-BMSR best_ucsf_segresnet.pth → BraTS 단일-레이블 NIfTI 출력

모델: SegResNet(spatial_dims=3, init_filters=32, in_channels=4, out_channels=3)
입력: T1n / T1c / T2f / T2w (4채널, 각각 별도 NIfTI)
출력: BraTS 레이블 (0=BG, 1=NCR, 2=ED, 3=ET)
"""
import logging
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

from core.config import settings

logger = logging.getLogger(__name__)

ROI_SIZE = (128, 128, 128)
_SEGRESNET_SINGLETON = None


def _load_model() -> torch.nn.Module:
    """SegResNet 싱글턴 로드 (최초 1회만 GPU/CPU 로 올림)"""
    global _SEGRESNET_SINGLETON
    if _SEGRESNET_SINGLETON is not None:
        return _SEGRESNET_SINGLETON

    model_path = settings.segresnet_model_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"SegResNet 가중치 없음: {model_path}\n"
            f"ml_pipeline/models/weights/best_ucsf_segresnet.pth 를 배치하세요."
        )

    from monai.networks.nets import SegResNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegResNet(
        spatial_dims=3,
        init_filters=32,
        in_channels=4,
        out_channels=3,
        dropout_prob=0.2,
    ).to(device)

    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt.get("model", ckpt)  # checkpoint dict or raw state_dict
    model.load_state_dict(state_dict)
    model.eval()

    _SEGRESNET_SINGLETON = model
    logger.info(f"SegResNet 로드 완료 ({device}) — {model_path.name}")
    return model


def _build_transforms():
    """MONAI val transforms (훈련 시 동일 파이프라인)"""
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd,
        Orientationd, Spacingd, NormalizeIntensityd,
        ConcatItemsd, EnsureTyped,
    )

    _KEYS = ["t1n", "t1c", "t2f", "t2w"]

    return Compose([
        LoadImaged(keys=_KEYS),
        EnsureChannelFirstd(keys=_KEYS),
        Orientationd(keys=_KEYS, axcodes="RAS"),
        Spacingd(keys=_KEYS, pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        NormalizeIntensityd(keys=_KEYS, nonzero=True, channel_wise=True),
        ConcatItemsd(keys=_KEYS, name="image"),
        EnsureTyped(keys=["image"], dtype=torch.float32),
    ])


def _multichannel_to_brats(preds: np.ndarray) -> np.ndarray:
    """
    3채널 이진 예측 → BraTS 단일 레이블
      preds[0] = WT (whole tumor)
      preds[1] = TC (tumor core)
      preds[2] = ET (enhancing tumor)

    우선순위: ET(3) > NCR(1) > ED(2) > BG(0)
    """
    seg = np.zeros(preds.shape[1:], dtype=np.int16)
    seg[preds[0] == 1] = 2   # ED (WT 중 TC 아닌 부분)
    seg[preds[1] == 1] = 1   # NCR (TC 중 ET 아닌 부분)
    seg[preds[2] == 1] = 3   # ET (최고 우선순위)
    return seg


def run_segresnet_inference(
    mri_paths: dict,
    subject_id: str,
    output_dir: Path,
) -> Path:
    """
    4채널 MRI → SegResNet → BraTS 레이블 NIfTI 저장

    Args:
        mri_paths: {"t1n": Path, "t1c": Path, "t2f": Path, "t2w": Path}
                   없는 모달리티는 호출 전 대체 처리 완료 상태 가정
        subject_id: 고유 식별자
        output_dir: 출력 폴더

    Returns:
        저장된 seg NIfTI 경로
    """
    from monai.inferers import sliding_window_inference

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{subject_id}_segresnet.nii.gz"

    # ── 입력 경로 검증 ────────────────────────────────────────────────────────
    required = ["t1n", "t1c", "t2f", "t2w"]
    for k in required:
        p = mri_paths.get(k)
        if p is None or not Path(p).exists():
            raise FileNotFoundError(f"MRI 파일 없음: {k} = {p}")

    # ── 전처리 ────────────────────────────────────────────────────────────────
    transforms = _build_transforms()
    data_dict = {k: str(mri_paths[k]) for k in required}
    data = transforms(data_dict)

    image = data["image"]  # MetaTensor [4, H, W, D]

    # affine 추출 (NIfTI 저장용) — t1n 기준 resampled affine
    affine = data["t1n"].meta.get("affine", None)
    if affine is None:
        affine = np.eye(4)
    elif hasattr(affine, "numpy"):
        affine = affine.numpy()

    # ── 추론 ─────────────────────────────────────────────────────────────────
    model = _load_model()
    device = next(model.parameters()).device
    image_tensor = image.unsqueeze(0).to(device)  # [1, 4, H, W, D]

    with torch.no_grad():
        logits = sliding_window_inference(
            inputs=image_tensor,
            roi_size=ROI_SIZE,
            sw_batch_size=1,
            predictor=model,
            overlap=0.5,
            mode="gaussian",
        )

    preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()[0]  # [3, H, W, D]

    # ── 레이블 변환 & 저장 ───────────────────────────────────────────────────
    seg_arr = _multichannel_to_brats(preds)
    nib.save(nib.Nifti1Image(seg_arr, affine), str(out_path))

    tumor_vox = int(np.sum(seg_arr > 0))
    logger.info(
        f"[{subject_id}] SegResNet 완료 → {out_path.name}  "
        f"(종양복셀={tumor_vox:,})"
    )
    return out_path
