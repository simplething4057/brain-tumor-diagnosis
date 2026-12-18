"""
T1c 패치 End-to-End 3D CNN 분류기
-------------------------------------
입력 : T1c MRI NIfTI → 64×64×64 패치 (종양 중심 기준)
출력 : GLI / MEN / MET 확률

아키텍처 (파라미터 ~3M):
  Conv3d(1→32)  + BN + ReLU + MaxPool3d(2)   → [32, 32, 32, 32]
  Conv3d(32→64) + BN + ReLU + MaxPool3d(2)   → [64, 16, 16, 16]
  Conv3d(64→128)+ BN + ReLU + MaxPool3d(2)   → [128, 8, 8, 8]
  Conv3d(128→256)+BN + ReLU + MaxPool3d(2)   → [256, 4, 4, 4]
  AdaptiveAvgPool3d(1) → Flatten → Dropout → FC(256→128) → FC(128→3)

패치 추출:
  seg 마스크 있음  → 종양 복셀 centroid 기준
  seg 마스크 없음  → Gaussian-smoothed T1c 최대 신호 위치
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from loguru import logger

PATCH_SIZE = (64, 64, 64)
LABEL_MAP = {"GLI": 0, "MEN": 1, "MET": 2}
INV_LABEL = {v: k for k, v in LABEL_MAP.items()}


# ── 전처리 유틸 ──────────────────────────────────────────────────────────────

def _load_nii(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    import nibabel as nib
    img = nib.load(str(path))
    vol = img.get_fdata().astype(np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    return vol, img.affine


def _zscore(vol: np.ndarray) -> np.ndarray:
    """비-zero 복셀 기준 Z-score 정규화."""
    mask = vol > 0
    if mask.sum() == 0:
        return vol
    mu = vol[mask].mean()
    sigma = vol[mask].std() + 1e-8
    out = np.zeros_like(vol)
    out[mask] = (vol[mask] - mu) / sigma
    return out


def _extract_patch(vol: np.ndarray, center: np.ndarray,
                   patch_size: tuple = PATCH_SIZE) -> np.ndarray:
    """
    볼륨에서 center 기준 patch_size 크기 패치 추출.
    경계를 벗어나는 부분은 zero-padding.
    """
    H, W, D = vol.shape
    ph, pw, pd = patch_size
    ch, cw, cd = int(round(center[0])), int(round(center[1])), int(round(center[2]))

    h0 = max(ch - ph // 2, 0)
    w0 = max(cw - pw // 2, 0)
    d0 = max(cd - pd // 2, 0)
    h1 = min(h0 + ph, H)
    w1 = min(w0 + pw, W)
    d1 = min(d0 + pd, D)

    crop = vol[h0:h1, w0:w1, d0:d1]
    patch = np.zeros(patch_size, dtype=np.float32)
    oh, ow, od = crop.shape
    patch[:oh, :ow, :od] = crop
    return patch


def extract_t1c_patch(
    t1c_path: Path | str,
    seg_path: Path | str | None = None,
    patch_size: tuple = PATCH_SIZE,
) -> np.ndarray:
    """
    T1c MRI → [1, H, W, D] float32 패치

    Args:
        t1c_path:  T1c NIfTI 경로
        seg_path:  세그멘테이션 마스크 (옵션; 있으면 종양 centroid 기준)
        patch_size: 출력 패치 크기 (기본 64×64×64)

    Returns:
        shape [1, H, W, D]
    """
    vol, _ = _load_nii(t1c_path)
    vol = _zscore(vol)

    if seg_path is not None and Path(seg_path).exists():
        seg, _ = _load_nii(seg_path)
        tumor_mask = seg > 0
        if tumor_mask.sum() > 0:
            center = np.argwhere(tumor_mask).mean(axis=0)
            logger.debug(f"패치 중심 (seg centroid): {center}")
        else:
            center = np.array(vol.shape) / 2.0
            logger.debug("seg 비어있음 → 볼륨 중심 사용")
    else:
        try:
            from scipy.ndimage import gaussian_filter
            smoothed = gaussian_filter(vol, sigma=3.0)
        except ImportError:
            smoothed = vol
        center = np.array(np.unravel_index(np.argmax(smoothed), smoothed.shape), dtype=float)
        logger.debug(f"패치 중심 (최대신호): {center}")

    patch = _extract_patch(vol, center, patch_size)
    return patch[np.newaxis]   # [1, H, W, D]


# ── 3D CNN 모델 ───────────────────────────────────────────────────────────────

class _TorchCNN3D:
    """
    T1c 패치 End-to-End 3D CNN.
    scikit-learn RF / _TorchMLP 와 동일한 fit / predict / predict_proba 인터페이스.

    fit() 입력 형태: patches [N, 1, H, W, D], y [N]
    """

    def __init__(
        self,
        patch_size: tuple = PATCH_SIZE,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 4,
        dropout: float = 0.5,
    ):
        self.patch_size = patch_size
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.dropout = dropout
        self._net = None
        self._device = None

    def _build_net(self):
        import torch.nn as nn

        def _block(in_c, out_c):
            return nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2, stride=2),
            )

        return nn.Sequential(
            _block(1,   32),
            _block(32,  64),
            _block(64,  128),
            _block(128, 256),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
        )

    def _device_torch(self):
        import torch
        if self._device is None:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return self._device

    # ── 학습 ──────────────────────────────────────────────────────────────────

    def fit(
        self,
        patches: np.ndarray,       # [N, 1, H, W, D]
        y: np.ndarray,             # [N] int
        class_weight: str = "balanced",
    ) -> None:
        import torch
        import torch.nn as nn

        device = self._device_torch()
        self._net = self._build_net().to(device)

        # 클래스 가중치
        weights = None
        if class_weight == "balanced":
            counts = np.bincount(y, minlength=3).astype(float)
            counts = np.where(counts == 0, 1.0, counts)
            w = 1.0 / counts
            w = w / w.sum() * 3
            weights = torch.tensor(w, dtype=torch.float32, device=device)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(
            self._net.parameters(), lr=self.lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs
        )

        X_t = torch.tensor(patches, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        N = len(X_t)

        self._net.train()
        for epoch in range(self.epochs):
            idx = np.random.permutation(N)
            total_loss = 0.0
            for start in range(0, N, self.batch_size):
                batch = idx[start : start + self.batch_size]
                xb = X_t[batch].to(device)
                yb = y_t[batch].to(device)
                optimizer.zero_grad()
                loss = criterion(self._net(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(
                    f"  [CNN3D] Epoch {epoch+1:3d}/{self.epochs} "
                    f"loss={total_loss / max(N // self.batch_size, 1):.4f}"
                )

        self._net.eval()
        logger.info("3D CNN 학습 완료")

    # ── 추론 ──────────────────────────────────────────────────────────────────

    def _forward(self, patches: np.ndarray) -> np.ndarray:
        import torch
        device = self._device_torch()
        self._net = self._net.to(device)
        X_t = torch.tensor(patches, dtype=torch.float32, device=device)
        with torch.no_grad():
            return self._net(X_t).cpu().numpy()

    def predict(self, patches: np.ndarray) -> np.ndarray:
        return self._forward(patches).argmax(axis=1)

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        logits = torch.tensor(self._forward(patches))
        return F.softmax(logits, dim=1).numpy()

    # ── 저장 / 로드 ───────────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"3D CNN 저장: {path}")

    @classmethod
    def load(cls, path: Path | str) -> "_TorchCNN3D":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"3D CNN 로드: {path}")
        return obj


# ── Kaggle 학습 pkl 호환 클래스 ───────────────────────────────────────────────
# Kaggle 노트북에서 __main__ 모듈로 저장된 2-class CNN (GLI/MEN)을 역직렬화할 때
# 백엔드 _CrossPlatformUnpickler가 아래 클래스로 리디렉션한다.

try:
    import torch
    import torch.nn as nn

    class TumorCNN3D(nn.Module):
        """Kaggle 2-class CNN 아키텍처 (GLI/MEN). pickle 역직렬화 전용."""

        def __init__(self, num_classes: int = 2, dropout: float = 0.5):
            super().__init__()

            def _block(in_c, out_c):
                return nn.Sequential(
                    nn.Conv3d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm3d(out_c),
                    nn.ReLU(inplace=True),
                    nn.MaxPool3d(kernel_size=2, stride=2),
                )

            self.encoder = nn.Sequential(
                _block(1, 32), _block(32, 64), _block(64, 128), _block(128, 256),
            )
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(dropout),
                nn.Linear(256, 128), nn.ReLU(inplace=True),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            return self.head(self.encoder(x))

except ImportError:
    # torch 없이 임포트되는 경우 (타입 힌트 등) — pickle 로드 시에는 torch 필수
    class TumorCNN3D:  # type: ignore[no-redef]
        pass


class _TorchCNN3DWrapper:
    """
    Kaggle pkl 래퍼 클래스 (pickle 역직렬화 전용).

    predict_proba → [N, 3] float32 (MET 열은 0.0 패딩)
    """

    def __init__(self, net=None, device_name="cpu", patch_size=PATCH_SIZE, label_map=None):
        self._net = net
        self._device_name = device_name
        self.patch_size = patch_size
        self.label_map = label_map or LABEL_MAP
        self._device = None

    def _get_device(self):
        if self._device is None:
            try:
                import torch
                if self._device_name == "cuda" and torch.cuda.is_available():
                    self._device = torch.device("cuda")
                else:
                    self._device = torch.device("cpu")
            except ImportError:
                self._device = None
        return self._device

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        device = self._get_device()
        self._net = self._net.to(device)
        X = torch.tensor(patches, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = self._net(X)
            probs = F.softmax(logits, dim=1).cpu().numpy()

        n = probs.shape[0]
        num_classes = probs.shape[1]
        full = np.zeros((n, 3), dtype=np.float32)
        full[:, :num_classes] = probs   # GLI=0, MEN=1; MET=2는 0.0
        return full


# ── 학습 헬퍼 (ml_pipeline 학습 스크립트에서 호출) ──────────────────────────

def build_patch_dataset(
    subject_dirs: list[Path],
    labels: list[str],
    t1c_key: str = "t1c",
    seg_key: str = "seg",
    patch_size: tuple = PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    피험자 디렉터리 목록 → (patches, y) 데이터셋

    각 subject_dir 안에 t1c*.nii.gz 와 seg*.nii.gz 가 존재한다고 가정.

    Returns:
        patches: [N, 1, H, W, D]
        y:       [N] int
    """
    patches_list, y_list = [], []

    for subj_dir, label in zip(subject_dirs, labels):
        subj_dir = Path(subj_dir)

        # t1c 파일 탐색
        t1c_candidates = (
            list(subj_dir.glob(f"*{t1c_key}*.nii.gz")) +
            list(subj_dir.glob(f"*{t1c_key}*.nii"))
        )
        seg_candidates = (
            list(subj_dir.glob(f"*{seg_key}*.nii.gz")) +
            list(subj_dir.glob(f"*{seg_key}*.nii"))
        )

        if not t1c_candidates:
            logger.warning(f"[{subj_dir.name}] T1c 파일 없음 — 건너뜀")
            continue

        t1c_path = t1c_candidates[0]
        seg_path = seg_candidates[0] if seg_candidates else None

        try:
            patch = extract_t1c_patch(t1c_path, seg_path, patch_size)
            patches_list.append(patch)
            y_list.append(LABEL_MAP[label])
        except Exception as e:
            logger.error(f"[{subj_dir.name}] 패치 추출 실패: {e}")

    patches = np.stack(patches_list, axis=0)   # [N, 1, H, W, D]
    y = np.array(y_list, dtype=np.int64)
    logger.info(f"데이터셋 구성 완료: {len(y)}개 패치")
    return patches, y
