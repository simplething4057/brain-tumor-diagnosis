"""
단위 테스트: utils/dicom_converter.py
- zip slip 보안 검증
- 빈 zip / DICOM 없는 zip 처리
- 정상 변환 경로 (dicom2nifti sys.modules 모킹)
"""
import io
import sys
import zipfile
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _make_zip(files: dict) -> io.BytesIO:
    """테스트용 zip 파일 생성. {파일명: 내용} → BytesIO"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    buf.seek(0)
    return buf


def _make_d2n_mock(tmp_nifti_name: str = "output.nii.gz"):
    """dicom2nifti 모듈 모킹 — convert_directory 호출 시 nii.gz 생성"""
    mock_d2n = MagicMock()
    mock_settings = MagicMock()
    mock_d2n.settings = mock_settings

    def fake_convert(src, dst, **kwargs):
        (Path(dst) / tmp_nifti_name).write_bytes(b"fake_nifti_data")

    mock_d2n.convert_directory.side_effect = fake_convert
    return mock_d2n, mock_settings


@pytest.fixture(autouse=True)
def mock_d2n_import():
    """모든 테스트에서 dicom2nifti import를 sys.modules로 가로챔"""
    mock_d2n, mock_settings = _make_d2n_mock()
    mock_d2n.settings = mock_settings
    with patch.dict(sys.modules, {
        "dicom2nifti": mock_d2n,
        "dicom2nifti.settings": mock_settings,
    }):
        yield mock_d2n, mock_settings


class TestDicomZipToNiftiSecurity:
    """zip slip 보안 테스트"""

    def test_absolute_path_in_zip_is_ignored(self, tmp_path, mock_d2n_import):
        """절대 경로 항목은 무시되어야 한다"""
        from utils.dicom_converter import dicom_zip_to_nifti

        buf = _make_zip({"/etc/passwd": b"bad", "normal.dcm": b"\x00" * 132})
        result = dicom_zip_to_nifti(buf, tmp_path, "seg")

        assert result.exists()
        # 절대 경로 파일이 생성되지 않았는지 확인
        assert not Path("/etc/passwd_copy").exists()

    def test_dotdot_path_in_zip_is_ignored(self, tmp_path, mock_d2n_import):
        """../상위 경로 항목은 무시되어야 한다"""
        from utils.dicom_converter import dicom_zip_to_nifti

        buf = _make_zip({"../../evil.dcm": b"bad", "good.dcm": b"\x00" * 132})
        result = dicom_zip_to_nifti(buf, tmp_path, "t1c")

        assert result.exists()
        assert not (tmp_path.parent.parent / "evil.dcm").exists()


class TestDicomZipToNiftiValidation:
    """입력 검증 테스트"""

    def test_empty_zip_raises_value_error(self, tmp_path, mock_d2n_import):
        """빈 zip → ValueError"""
        from utils.dicom_converter import dicom_zip_to_nifti

        buf = _make_zip({})
        with pytest.raises(ValueError, match="DICOM"):
            dicom_zip_to_nifti(buf, tmp_path, "seg")

    def test_no_dcm_files_raises_value_error(self, tmp_path, mock_d2n_import):
        """DICOM 없는 zip (.txt 만 있음) → ValueError"""
        from utils.dicom_converter import dicom_zip_to_nifti

        buf = _make_zip({"readme.txt": b"hello", "image.png": b"png_data"})
        with pytest.raises(ValueError, match="DICOM"):
            dicom_zip_to_nifti(buf, tmp_path, "seg")

    def test_conversion_no_output_raises_value_error(self, tmp_path, mock_d2n_import):
        """변환 성공했으나 nii 파일 없음 → ValueError"""
        from utils.dicom_converter import dicom_zip_to_nifti

        mock_d2n, _ = mock_d2n_import
        mock_d2n.convert_directory.side_effect = lambda src, dst, **kw: None  # 아무것도 생성 안 함

        buf = _make_zip({"slice001.dcm": b"\x00" * 132})
        with pytest.raises(ValueError, match="변환 결과"):
            dicom_zip_to_nifti(buf, tmp_path, "seg")


class TestDicomZipToNiftiSuccess:
    """정상 변환 경로 테스트"""

    def test_returns_nii_gz_path(self, tmp_path, mock_d2n_import):
        """변환 성공 시 .nii.gz 경로 반환"""
        from utils.dicom_converter import dicom_zip_to_nifti

        buf = _make_zip({"slice001.dcm": b"\x00" * 132, "slice002.dcm": b"\x00" * 132})
        result = dicom_zip_to_nifti(buf, tmp_path, "t1c")

        assert result == tmp_path / "t1c.nii.gz"
        assert result.exists()
        assert result.read_bytes() == b"fake_nifti_data"

    def test_modality_name_used_in_output(self, tmp_path, mock_d2n_import):
        """모달리티 이름이 출력 파일명에 사용되는지 확인"""
        from utils.dicom_converter import dicom_zip_to_nifti

        for mod in ("t1c", "t1n", "t2f", "t2w", "seg"):
            sub = tmp_path / mod
            sub.mkdir()
            buf = _make_zip({"slice.dcm": b"\x00" * 132})
            result = dicom_zip_to_nifti(buf, sub, mod)
            assert result.name == f"{mod}.nii.gz"

    def test_files_without_extension_are_included(self, tmp_path, mock_d2n_import):
        """확장자 없는 파일도 DICOM으로 간주하여 포함 (convert_directory 호출됨)"""
        from utils.dicom_converter import dicom_zip_to_nifti

        mock_d2n, _ = mock_d2n_import
        buf = _make_zip({"IM-0001-0001": b"\x00" * 132})
        result = dicom_zip_to_nifti(buf, tmp_path, "seg")

        assert result.exists()
        mock_d2n.convert_directory.assert_called_once()

    def test_settings_disable_called(self, tmp_path, mock_d2n_import):
        """비직교 슬라이스 허용 설정 메서드가 호출되는지 확인"""
        from utils.dicom_converter import dicom_zip_to_nifti

        _, mock_settings = mock_d2n_import
        buf = _make_zip({"slice.dcm": b"\x00" * 132})
        dicom_zip_to_nifti(buf, tmp_path, "seg")

        mock_settings.disable_validate_orthogonal.assert_called_once()
        mock_settings.disable_validate_slice_increment.assert_called_once()
