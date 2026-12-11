"""
DICOM zip 시리즈 → NIfTI 변환 유틸리티
"""
import zipfile
import shutil
import tempfile
from pathlib import Path

from loguru import logger


def dicom_zip_to_nifti(zip_file_obj, out_dir: Path, modality_name: str) -> Path:
    """
    zip 파일 객체 안의 DICOM 시리즈를 NIfTI(.nii.gz)로 변환.

    Args:
        zip_file_obj : UploadFile.file (파일 유사 객체)
        out_dir      : NIfTI 파일을 저장할 디렉터리
        modality_name: 모달리티 이름 (저장 파일명 접두사, e.g. "t1c")

    Returns:
        변환된 NIfTI 파일 경로
    """
    import dicom2nifti
    import dicom2nifti.settings as d2n_settings

    # 비직교/불균일 슬라이스 간격 허용 (임상 DICOM 대응)
    d2n_settings.disable_validate_orthogonal()
    d2n_settings.disable_validate_slice_increment()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dicom_dir = tmp_path / "dicom"
        dicom_dir.mkdir()
        nifti_dir = tmp_path / "nifti"
        nifti_dir.mkdir()

        # zip 압축 해제 — zip slip 방지 후 .dcm 만 추출
        with zipfile.ZipFile(zip_file_obj, "r") as zf:
            for member in zf.namelist():
                m_path = Path(member)
                if m_path.is_absolute() or ".." in m_path.parts:
                    logger.warning(f"zip 내 위험 경로 무시: {member}")
                    continue
                name_lower = m_path.name.lower()
                if name_lower.endswith(".dcm") or ("." not in m_path.name):
                    dest = dicom_dir / m_path.name
                    with zf.open(member) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        dcm_files = list(dicom_dir.glob("*"))
        if not dcm_files:
            raise ValueError("zip 내 DICOM(.dcm) 파일을 찾을 수 없습니다.")

        logger.info(f"[{modality_name}] DICOM {len(dcm_files)}개 발견 → NIfTI 변환 중")
        dicom2nifti.convert_directory(str(dicom_dir), str(nifti_dir), compression=True)

        nifti_files = list(nifti_dir.glob("*.nii.gz")) + list(nifti_dir.glob("*.nii"))
        if not nifti_files:
            raise ValueError("DICOM → NIfTI 변환 결과가 없습니다. DICOM 파일을 확인해주세요.")

        src = nifti_files[0]
        ext = ".nii.gz" if src.name.endswith(".nii.gz") else ".nii"
        out_path = out_dir / f"{modality_name}{ext}"
        shutil.copy2(src, out_path)

        logger.info(f"[{modality_name}] 변환 완료 → {out_path}")
        return out_path
