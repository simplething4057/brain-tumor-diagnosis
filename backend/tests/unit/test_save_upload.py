"""
단위 테스트: routes._save_upload 헬퍼
- NIfTI 파일 직접 저장
- DICOM zip → 변환 경로 분기
"""
import io
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class _FakeUpload:
    """UploadFile 최소 구현체"""
    def __init__(self, filename: str, content: bytes = b"data"):
        self.filename = filename
        self.file = io.BytesIO(content)
        self.size = len(content)


class TestSaveUploadNifti:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_nii_file_saved_directly(self, tmp_path):
        from api.routes import _save_upload

        upload = _FakeUpload("brain.nii", b"nifti_content")
        path, ext = self._run(_save_upload(upload, tmp_path, "t1c"))

        assert path == tmp_path / "t1c.nii"
        assert path.read_bytes() == b"nifti_content"
        assert ext == ".nii"

    def test_nii_gz_file_saved_directly(self, tmp_path):
        from api.routes import _save_upload

        upload = _FakeUpload("brain.nii.gz", b"gz_content")
        path, ext = self._run(_save_upload(upload, tmp_path, "seg"))

        assert path == tmp_path / "seg.nii.gz"
        assert ext == ".nii.gz"

    def test_zip_triggers_dicom_conversion(self, tmp_path):
        from api.routes import _save_upload

        fake_nii = tmp_path / "seg.nii.gz"
        fake_nii.write_bytes(b"converted_nifti")

        upload = _FakeUpload("dicom_series.zip", b"zip_bytes")

        with patch("api.routes.asyncio.to_thread") as mock_thread:
            # to_thread는 코루틴처럼 동작해야 함
            async def fake_to_thread(fn, *args, **kwargs):
                return fake_nii
            mock_thread.side_effect = fake_to_thread

            path, ext = self._run(_save_upload(upload, tmp_path, "seg"))

        assert path == fake_nii
        assert ext == ".nii.gz"

    def test_zip_extension_case_insensitive(self, tmp_path):
        """대소문자 무관하게 zip 처리"""
        from api.routes import _save_upload

        fake_nii = tmp_path / "t1c.nii"
        fake_nii.write_bytes(b"data")

        upload = _FakeUpload("DICOM.ZIP", b"zip_bytes")

        with patch("api.routes.asyncio.to_thread") as mock_thread:
            async def fake_to_thread(fn, *args, **kwargs):
                return fake_nii
            mock_thread.side_effect = fake_to_thread

            path, ext = self._run(_save_upload(upload, tmp_path, "t1c"))

        assert path == fake_nii


class TestGetNiiExtEdgeCases:
    """_get_nii_ext 추가 엣지 케이스"""

    def test_dicom_zip_not_matched(self):
        from api.routes import _get_nii_ext
        # zip 파일은 _get_nii_ext가 아닌 _save_upload에서 처리
        result = _get_nii_ext("dicom.zip")
        assert result == ".nii"  # zip 자체는 .nii 반환 (상위에서 분기됨)

    def test_long_path_with_nii_gz(self):
        from api.routes import _get_nii_ext
        result = _get_nii_ext("/very/long/path/to/file.nii.gz")
        assert result == ".nii.gz"
