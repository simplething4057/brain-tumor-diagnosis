"""
검증 프레임워크 데모 실행 스크립트.

nibabel로 합성 NIfTI seg 파일을 생성하고, dry_run 모드로 검증 메트릭을 출력한다.
실제 BraTS 데이터가 없어도 프레임워크 동작을 확인할 수 있다.

사용법:
    python validation/run_demo.py
"""
import sys
import shutil
import tempfile
from pathlib import Path

# backend root를 sys.path에 추가
_root = str(Path(__file__).resolve().parents[1])
if _root not in sys.path:
    sys.path.insert(0, _root)


def _create_fake_nifti(out_path: Path, label_voxel: int = 1):
    """32³ 합성 NIfTI seg 파일 생성 (nibabel 필요)."""
    import numpy as np
    import nibabel as nib

    data = np.zeros((32, 32, 32), dtype=np.int16)
    # label_voxel 값으로 중심 8×8×8 블록 채우기
    data[12:20, 12:20, 12:20] = label_voxel
    affine = np.eye(4)
    affine[:3, :3] *= 2.0  # 2 mm 복셀 크기
    nib.save(nib.Nifti1Image(data, affine), str(out_path))


def build_synthetic_dataset(base_dir: Path, n_per_class: int = 5) -> Path:
    """GLI/MEN/MET 서브폴더 구조를 갖는 합성 데이터셋을 생성한다."""
    class_voxels = {"GLI": 1, "MEN": 2, "MET": 3}

    for cls, voxel_val in class_voxels.items():
        for i in range(1, n_per_class + 1):
            subject_id = f"{cls.lower()}_{i:03d}"
            subject_dir = base_dir / cls / subject_id
            subject_dir.mkdir(parents=True, exist_ok=True)
            seg_file = subject_dir / f"{subject_id}-seg.nii.gz"
            _create_fake_nifti(seg_file, label_voxel=voxel_val)

    total = n_per_class * 3
    print(f"[데모] 합성 데이터셋 생성 완료: {total}개 케이스 ({base_dir})")
    return base_dir


def main():
    from validation.validate_model import run_validation

    tmp = Path(tempfile.mkdtemp(prefix="btd_demo_"))
    try:
        dataset_dir = build_synthetic_dataset(tmp, n_per_class=6)

        print("\n[데모] dry_run 모드로 검증 실행 중 (실제 ML 모델 불필요)...\n")
        report = run_validation(
            data_dir=dataset_dir,
            verbose=True,
            dry_run=True,
        )

        print(f"\n[데모] 총 {report['metrics']['n_cases']}개 케이스 처리됨")
        print(f"[데모] Accuracy: {report['metrics']['accuracy']:.1%}")
        if "roc_auc_macro" in report["metrics"]:
            print(f"[데모] ROC-AUC: {report['metrics']['roc_auc_macro']:.4f}")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n[데모] 임시 디렉토리 삭제 완료")


if __name__ == "__main__":
    main()
