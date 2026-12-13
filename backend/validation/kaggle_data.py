"""
Kaggle 뇌종양 데이터셋 다운로드 및 검증용 디렉토리 준비 헬퍼

지원 데이터셋:
  1. BraTS 2024 (Kaggle 호스팅) — NIfTI 형식, GLI/MEN/MET 타입별 별도 폴더
     https://www.kaggle.com/competitions/brats-2024-seg-gli
     https://www.kaggle.com/competitions/brats-2024-seg-men
     https://www.kaggle.com/competitions/brats-2024-seg-mets

  2. Brain Tumor Segmentation (공개 데이터셋) — NIfTI 형식
     https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1

  3. BraTS 2023 Official (Synapse 등록 필요)
     https://www.synapse.org/#!Synapse:syn51156910

사용법:
    python kaggle_data.py --task gli --dest /path/to/data --max_per_class 20
    python kaggle_data.py --task all --dest /path/to/data --max_per_class 10

선행 조건:
    pip install kaggle
    ~/.kaggle/kaggle.json  (Kaggle API 토큰)
    — Kaggle 프로필 → Account → API → Create New API Token
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

# ── Kaggle 데이터셋 정보 ──────────────────────────────────────────────────────

KAGGLE_DATASETS = {
    "gli": {
        "source": "competition",
        "id": "brats-2024-seg-gli",
        "label": "GLI",
        "seg_glob": "**/*-seg.nii.gz",
        "description": "BraTS 2024 Glioma Segmentation (공식 경쟁 데이터)",
    },
    "men": {
        "source": "competition",
        "id": "brats-2024-seg-men",
        "label": "MEN",
        "seg_glob": "**/*-seg.nii.gz",
        "description": "BraTS 2024 Meningioma Segmentation (공식 경쟁 데이터)",
    },
    "met": {
        "source": "competition",
        "id": "brats-2024-seg-mets",
        "label": "MET",
        "seg_glob": "**/*-seg.nii.gz",
        "description": "BraTS 2024 Metastases Segmentation (공식 경쟁 데이터)",
    },
    "brats2021": {
        "source": "dataset",
        "id": "dschettler8845/brats-2021-task1",
        "label": "GLI",
        "seg_glob": "**/*_seg.nii.gz",
        "description": "BraTS 2021 Task 1 (Glioma 전용, 공개 데이터셋)",
    },
}


def _check_kaggle_installed() -> bool:
    try:
        import kaggle  # noqa: F401
        return True
    except ImportError:
        print("⚠️  kaggle 패키지가 설치되어 있지 않습니다.")
        print("   pip install kaggle")
        return False


def _check_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("⚠️  Kaggle API 토큰이 없습니다.")
        print("   1. https://www.kaggle.com/settings → Account → API → Create New API Token")
        print(f"   2. 다운로드된 kaggle.json을 {kaggle_json} 에 저장")
        print("   3. chmod 600 ~/.kaggle/kaggle.json  (Unix/Mac)")
        return False
    return True


def download_dataset(
    task: str,
    dest: Path,
    *,
    max_per_class: int = 20,
    verbose: bool = True,
) -> Path:
    """
    Kaggle 데이터셋을 다운로드하고 검증용 디렉토리 구조로 정리한다.

    Args:
        task: 'gli' | 'men' | 'met' | 'brats2021' | 'all'
        dest: 저장할 로컬 디렉토리
        max_per_class: 클래스당 최대 케이스 수 (None이면 전체)
        verbose: 진행 상황 출력 여부

    Returns:
        정리된 데이터가 담긴 디렉토리 경로
    """
    if not _check_kaggle_installed() or not _check_kaggle_credentials():
        raise EnvironmentError("Kaggle 환경 준비가 필요합니다.")

    import kaggle

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    tasks = list(KAGGLE_DATASETS.keys()) if task == "all" else [task]
    output_dir = dest / "validation_dataset"
    output_dir.mkdir(exist_ok=True)

    for t in tasks:
        if t not in KAGGLE_DATASETS:
            print(f"알 수 없는 태스크: {t} (지원: {list(KAGGLE_DATASETS.keys())})")
            continue

        info = KAGGLE_DATASETS[t]
        label = info["label"]
        raw_dir = dest / "raw" / t
        raw_dir.mkdir(parents=True, exist_ok=True)

        if verbose:
            print(f"\n📥 {info['description']} 다운로드 중...")

        try:
            if info["source"] == "competition":
                kaggle.api.competition_download_files(
                    info["id"], path=str(raw_dir), quiet=not verbose
                )
            else:
                kaggle.api.dataset_download_files(
                    info["id"], path=str(raw_dir), unzip=True, quiet=not verbose
                )
        except Exception as e:
            print(f"❌ 다운로드 실패 ({t}): {e}")
            print("   BraTS 경쟁 데이터는 사전 동의가 필요합니다:")
            print(f"   https://www.kaggle.com/competitions/{info.get('id', '')}/rules")
            continue

        # ZIP 압축 해제
        for zip_file in raw_dir.glob("*.zip"):
            if verbose:
                print(f"   압축 해제: {zip_file.name}")
            with zipfile.ZipFile(zip_file) as zf:
                zf.extractall(raw_dir)

        # seg 파일 수집 → label 서브폴더로 복사
        label_dir = output_dir / label
        label_dir.mkdir(exist_ok=True)

        seg_files = sorted(raw_dir.glob(info["seg_glob"]))
        if max_per_class:
            seg_files = seg_files[:max_per_class]

        copied = 0
        for seg in seg_files:
            subject_id = seg.parent.name or seg.stem.replace("-seg", "").replace("_seg", "")
            subject_dest = label_dir / subject_id
            subject_dest.mkdir(exist_ok=True)
            shutil.copy2(seg, subject_dest / seg.name)
            copied += 1

        if verbose:
            print(f"   ✅ {label} 클래스: {copied}개 케이스 준비 완료 → {label_dir}")

    if verbose:
        _print_dataset_summary(output_dir)

    return output_dir


def _print_dataset_summary(output_dir: Path):
    """준비된 데이터셋 요약 출력."""
    print(f"\n{'='*50}")
    print(f"  검증 데이터셋 준비 완료")
    print(f"  경로: {output_dir}")
    print(f"{'='*50}")
    total = 0
    for label in ("GLI", "MEN", "MET"):
        label_dir = output_dir / label
        if label_dir.exists():
            n = sum(1 for d in label_dir.iterdir() if d.is_dir())
            print(f"  {label}: {n}개 케이스")
            total += n
    print(f"  합계: {total}개 케이스")
    print(f"{'='*50}")
    print(f"\n다음 명령으로 검증을 실행하세요:")
    print(f"  python validate_model.py --data_dir {output_dir}")


def create_sample_manifest(
    output_dir: Path,
    *,
    n_per_class: int = 5,
) -> Path:
    """
    실제 데이터 없이 구조 테스트용 manifest.csv 샘플을 생성한다.
    실제 seg 파일은 없으므로 검증 실행 시 케이스가 건너뛰어진다.
    """
    import csv

    manifest_path = output_dir / "manifest.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label in ("GLI", "MEN", "MET"):
        for i in range(1, n_per_class + 1):
            subject_id = f"{label.lower()}_sample_{i:03d}"
            rows.append({
                "subject_id": subject_id,
                "label": label,
                "seg_path": f"cases/{subject_id}/{subject_id}-seg.nii.gz",
            })

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subject_id", "label", "seg_path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"샘플 manifest 생성 완료: {manifest_path}")
    print(f"  ({len(rows)}개 케이스, 실제 파일은 없음 — 구조 테스트용)")
    return manifest_path


def print_setup_guide():
    """Kaggle 데이터 준비 가이드 출력."""
    guide = """
╔══════════════════════════════════════════════════════════════╗
║          BraTS 검증 데이터 준비 가이드                        ║
╚══════════════════════════════════════════════════════════════╝

옵션 1 — Kaggle API 자동 다운로드 (권장)
─────────────────────────────────────────
1. pip install kaggle
2. https://www.kaggle.com/settings → API → Create New API Token
3. ~/.kaggle/kaggle.json 에 토큰 저장
4. BraTS 2024 경쟁 규칙 동의 (각 URL 접속 → Join Competition):
   - https://www.kaggle.com/competitions/brats-2024-seg-gli
   - https://www.kaggle.com/competitions/brats-2024-seg-men
   - https://www.kaggle.com/competitions/brats-2024-seg-mets
5. 다운로드 실행:
   python kaggle_data.py --task all --dest ./data --max_per_class 20

옵션 2 — 수동 준비 (소량 테스트)
──────────────────────────────────
1. BraTS 2023/2024 데이터를 보유 중이라면 아래 구조로 배치:
   data/
   ├── GLI/
   │   ├── BraTS-GLI-00001-000/
   │   │   └── BraTS-GLI-00001-000-seg.nii.gz
   │   └── BraTS-GLI-00002-000/
   │       └── BraTS-GLI-00002-000-seg.nii.gz
   ├── MEN/
   │   └── ...
   └── MET/
       └── ...
2. 검증 실행:
   python validate_model.py --data_dir ./data

옵션 3 — BraTS 2021 공개 데이터셋 (Glioma 전용, 무료)
───────────────────────────────────────────────────────
   python kaggle_data.py --task brats2021 --dest ./data --max_per_class 20
   (이 경우 GLI만 검증 가능)

검증 출력 예시:
───────────────
  Accuracy     : 87.5%
  Macro F1     : 0.8612
  GLI: P=92%  R=88%  F1=90%  (n=20)
  MEN: P=85%  R=83%  F1=84%  (n=20)
  MET: P=89%  R=91%  F1=90%  (n=20)
"""
    print(guide)


def main():
    parser = argparse.ArgumentParser(
        description="Kaggle BraTS 데이터 다운로드 및 검증 준비",
    )
    parser.add_argument(
        "--task",
        choices=["gli", "men", "met", "brats2021", "all"],
        default="all",
        help="다운로드할 BraTS 태스크 (기본: all)",
    )
    parser.add_argument("--dest", default="./validation_data", help="저장 경로")
    parser.add_argument("--max_per_class", type=int, default=20, help="클래스당 최대 케이스 수")
    parser.add_argument("--guide", action="store_true", help="준비 가이드 출력")
    args = parser.parse_args()

    if args.guide:
        print_setup_guide()
        return

    download_dataset(
        task=args.task,
        dest=Path(args.dest),
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
