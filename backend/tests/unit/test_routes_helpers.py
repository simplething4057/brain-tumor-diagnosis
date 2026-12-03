"""
단위 테스트: api/routes.py 헬퍼 함수
"""
import tempfile
from pathlib import Path

import pytest


# routes 모듈에서 순수 헬퍼 함수만 임포트 (FastAPI 앱 불필요)
from api.routes import _get_nii_ext, _find_nii_file


class TestGetNiiExt:
    def test_nii_gz(self):
        assert _get_nii_ext("brain.nii.gz") == ".nii.gz"

    def test_nii(self):
        assert _get_nii_ext("brain.nii") == ".nii"

    def test_none(self):
        assert _get_nii_ext(None) == ".nii"

    def test_empty(self):
        assert _get_nii_ext("") == ".nii"

    def test_uppercase_treated_as_nii(self):
        # 대소문자 구분 없이 처리 — .NII.GZ 는 endswith(".nii.gz") 미매칭 → .nii 반환
        assert _get_nii_ext("brain.NII.GZ") == ".nii"


class TestFindNiiFile:
    def test_finds_nii_gz(self, tmp_path):
        (tmp_path / "seg.nii.gz").write_bytes(b"dummy")
        result = _find_nii_file(tmp_path, "seg")
        assert result is not None
        assert result.name == "seg.nii.gz"

    def test_finds_nii(self, tmp_path):
        (tmp_path / "seg.nii").write_bytes(b"dummy")
        result = _find_nii_file(tmp_path, "seg")
        assert result is not None
        assert result.name == "seg.nii"

    def test_prefers_nii_gz_over_nii(self, tmp_path):
        (tmp_path / "seg.nii.gz").write_bytes(b"gz")
        (tmp_path / "seg.nii").write_bytes(b"nii")
        result = _find_nii_file(tmp_path, "seg")
        assert result.name == "seg.nii.gz"

    def test_returns_none_when_missing(self, tmp_path):
        result = _find_nii_file(tmp_path, "seg")
        assert result is None

    def test_returns_none_nonexistent_dir(self, tmp_path):
        result = _find_nii_file(tmp_path / "nonexistent", "seg")
        assert result is None
