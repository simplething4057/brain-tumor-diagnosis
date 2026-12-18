"""
Kaggle에서 학습된 cnn3d_classifier.pkl 추론 테스트
=================================================

사용법:
  python test_kaggle_pkl.py
  python test_kaggle_pkl.py --pkl path/to/cnn3d_classifier.pkl
  python test_kaggle_pkl.py --t1c path/to/t1c.nii.gz
"""
import sys, argparse, pickle
from pathlib import Path
import numpy as np

ML_ROOT = Path(__file__).parent
sys.path.insert(0, str(ML_ROOT))

# pickle 로드 시 __main__ 모듈에서 클래스를 찾으므로 여기에 정의
try:
    import torch
    import torch.nn as nn

    class TumorCNN3D(nn.Module):
        def __init__(self, num_classes: int = 2, dropout: float = 0.5):
            super().__init__()
            def _block(in_c, out_c):
                return nn.Sequential(
                    nn.Conv3d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm3d(out_c), nn.ReLU(inplace=True),
                    nn.MaxPool3d(kernel_size=2, stride=2),
                )
            self.encoder = nn.Sequential(
                _block(1, 32), _block(32, 64), _block(64, 128), _block(128, 256),
            )
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(dropout),
                nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, num_classes),
            )
        def forward(self, x):
            return self.head(self.encoder(x))

    class _TorchCNN3DWrapper:
        def __init__(self, net, device_name, patch_size, label_map):
            self._net = net.cpu()
            self._device_name = device_name
            self.patch_size = patch_size
            self.label_map = label_map
            self._device = None

        def _get_device(self):
            if self._device is None:
                if self._device_name == 'cuda' and torch.cuda.is_available():
                    self._device = torch.device('cuda')
                else:
                    self._device = torch.device('cpu')
            return self._device

        def predict_proba(self, patches):
            import torch.nn.functional as F
            device = self._get_device()
            self._net = self._net.to(device)
            X = torch.tensor(patches, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits = self._net(X)
                probs = F.softmax(logits, dim=1).cpu().numpy()
            n = probs.shape[0]
            full = np.zeros((n, 3), dtype=np.float32)
            full[:, 0] = probs[:, 0]  # GLI
            full[:, 1] = probs[:, 1]  # MEN
            return full

except ImportError:
    pass

from src.classifier.cnn3d_classifier import extract_t1c_patch, INV_LABEL


def test(pkl_path: Path, t1c_path: Path, seg_path: Path | None = None):
    # ── 모델 로드 ─────────────────────────────────────────────────────────────
    print(f"\n모델 로드: {pkl_path.name}  ({pkl_path.stat().st_size/1e6:.1f} MB)")
    with open(pkl_path, "rb") as f:
        model = pickle.load(f)
    print("  로드 완료")

    # ── 패치 추출 ─────────────────────────────────────────────────────────────
    print(f"\n패치 추출: {t1c_path.name}")
    if seg_path:
        print(f"  seg: {seg_path.name}")
    patch = extract_t1c_patch(t1c_path, seg_path=seg_path)   # [1, 64, 64, 64]
    patches = patch[np.newaxis]                                # [1, 1, 64, 64, 64]
    print(f"  shape={patches.shape}  min={patch.min():.3f}  max={patch.max():.3f}")

    # ── 추론 ──────────────────────────────────────────────────────────────────
    print("\n추론 실행...")
    proba = model.predict_proba(patches)[0]
    pred_idx = int(np.argmax(proba))
    prediction = INV_LABEL[pred_idx]
    confidence = float(proba[pred_idx])

    print("\n" + "="*50)
    print(f"  예측 결과 : {prediction}")
    print(f"  신뢰도    : {confidence:.4f} ({confidence*100:.1f}%)")
    print("-"*50)
    bar_width = 30
    for lbl, p in zip(["GLI", "MEN", "MET"], proba):
        bar = "#" * int(p * bar_width)
        marker = " <-- 예측" if lbl == prediction else ""
        print(f"  {lbl}: {p:.4f}  |{bar:<{bar_width}}|{marker}")
    print("="*50)

    return {"prediction": prediction, "confidence": confidence,
            "gli_prob": float(proba[0]), "men_prob": float(proba[1]), "met_prob": float(proba[2])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default=None, help="pkl 파일 경로")
    parser.add_argument("--t1c", default=None, help="T1c NIfTI 경로")
    parser.add_argument("--seg", default=None, help="seg NIfTI 경로 (옵션)")
    args = parser.parse_args()

    # pkl 경로 결정
    pkl_path = Path(args.pkl) if args.pkl else ML_ROOT / "models" / "weights" / "cnn3d_classifier.pkl"
    if not pkl_path.exists():
        print(f"\npkl 파일 없음: {pkl_path}")
        print("Kaggle Output 탭에서 다운로드 후 아래 경로에 배치하세요:")
        print(f"  {pkl_path}")
        return 1

    # T1c 경로: 명시 없으면 Downloads의 Mets_009 사용
    if args.t1c:
        t1c_path = Path(args.t1c)
        seg_path = Path(args.seg) if args.seg else None
    else:
        # 기본 테스트 케이스 자동 탐색
        candidates = [
            (Path(r"C:\Users\USER\Downloads\Mets_009\t1_gd.nii.gz"),
             None),
            (Path(r"C:\Users\USER\Downloads\Mets_009\bravo.nii.gz"),
             None),
            (Path(r"C:\Users\USER\Downloads\Mets_021\t1_pre.nii.gz"),
             None),
        ]
        t1c_path, seg_path = None, None
        for t1c, seg in candidates:
            if t1c.exists():
                t1c_path, seg_path = t1c, seg
                break

        if t1c_path is None:
            print("\n기본 테스트 케이스 없음.")
            print("--t1c 옵션으로 T1c 파일 경로를 직접 지정하세요:")
            print("  python test_kaggle_pkl.py --t1c your_t1c.nii.gz")
            return 1

    test(pkl_path, t1c_path, seg_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
