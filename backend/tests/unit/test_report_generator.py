"""
단위 테스트: rag/report_generator.py
- _format_features()
- _build_clinical_hints()
- generate_report() (LLM 모킹)
"""
import pytest
from unittest.mock import patch, AsyncMock


# report_generator는 임포트 시 chromadb를 초기화하므로 vector_store를 모킹
@pytest.fixture(autouse=True)
def mock_vector_store():
    with patch("rag.report_generator.vector_store") as m:
        m.query.return_value = ["참고 문헌 샘플 텍스트"]
        yield m


from rag.report_generator import _format_features, _build_clinical_hints


# ── _format_features ──────────────────────────────────────────────────────────

class TestFormatFeatures:
    def _gli_feats(self, **overrides):
        base = {
            "gli_total_volume_mm3": 15000.0,
            "gli_et_ratio": 0.25,
            "gli_edema_ratio": 0.35,
            "gli_core_ratio": 0.10,
            "gli_lesion_count": 1,
            "gli_has_tumor": True,
        }
        base.update(overrides)
        return base

    def test_returns_string(self):
        result = _format_features(self._gli_feats(), "GLI")
        assert isinstance(result, str)

    def test_contains_volume(self):
        result = _format_features(self._gli_feats(), "GLI")
        assert "mm³" in result or "cm³" in result

    def test_contains_ratio_percent(self):
        result = _format_features(self._gli_feats(), "GLI")
        assert "%" in result

    def test_empty_feats(self):
        result = _format_features({}, "GLI")
        assert result == "특징 데이터 없음"

    def test_none_feats(self):
        result = _format_features({}, "GLI")
        assert "없음" in result

    def test_prefix_lowercase(self):
        # MET 전달 시 met_ 접두어 키를 사용해야 함
        feats = {
            "met_total_volume_mm3": 5000.0,
            "met_et_ratio": 0.4,
            "met_edema_ratio": 0.6,
            "met_core_ratio": 0.15,
            "met_lesion_count": 3,
            "met_has_tumor": True,
        }
        result = _format_features(feats, "MET")
        assert "%" in result


# ── _build_clinical_hints ─────────────────────────────────────────────────────

class TestBuildClinicalHints:
    def _base_feats(self, prediction="GLI", **overrides):
        p = prediction.lower()
        base = {
            f"{p}_et_ratio": 0.0,
            f"{p}_edema_ratio": 0.0,
            f"{p}_core_ratio": 0.0,
            f"{p}_total_volume_mm3": 0.0,
            f"{p}_lesion_count": 1,
        }
        # 접두어 없이 넘어온 키에 p_ 접두어 자동 적용
        for k, v in overrides.items():
            full_key = f"{p}_{k}" if not k.startswith(p + "_") else k
            base[full_key] = v
        return base

    def test_high_et_ratio_hint(self):
        feats = self._base_feats(et_ratio=0.4)
        result = _build_clinical_hints(feats, "GLI")
        assert "조영 증강 분율 높음" in result

    def test_low_et_ratio_hint(self):
        feats = self._base_feats(et_ratio=0.05)
        result = _build_clinical_hints(feats, "GLI")
        assert "저등급" in result or "낮음" in result

    def test_extensive_edema_hint(self):
        feats = self._base_feats(edema_ratio=0.6)
        result = _build_clinical_hints(feats, "GLI")
        assert "광범위 주변 부종" in result

    def test_high_core_ratio_hint(self):
        feats = self._base_feats(core_ratio=0.25)
        result = _build_clinical_hints(feats, "GLI")
        assert "괴사 중심부" in result

    def test_multiple_lesions_hint(self):
        feats = self._base_feats(lesion_count=3)
        result = _build_clinical_hints(feats, "GLI")
        assert "다발성" in result or "3개" in result

    def test_large_volume_hint(self):
        feats = self._base_feats(total_volume_mm3=35000.0)
        result = _build_clinical_hints(feats, "GLI")
        assert "대형" in result or "수술" in result

    def test_returns_bullet_list(self):
        feats = self._base_feats()
        result = _build_clinical_hints(feats, "GLI")
        assert result.startswith("- ")

    def test_men_signal_map(self):
        feats = self._base_feats("MEN")
        result = _build_clinical_hints(feats, "MEN")
        assert "dural tail" in result or "경막" in result

    def test_met_signal_map(self):
        feats = self._base_feats("MET")
        result = _build_clinical_hints(feats, "MET")
        assert "전이" in result or "피질" in result


# ── generate_report (LLM 모킹) ────────────────────────────────────────────────

class TestGenerateReport:
    @pytest.mark.asyncio
    async def test_calls_claude_when_backend_is_claude(self):
        from rag import report_generator
        with patch.object(report_generator, "_call_claude", new=AsyncMock(return_value="**[촬영 정보]**\n테스트")) as mock_claude, \
             patch.object(report_generator.settings, "llm_backend", "claude"), \
             patch.object(report_generator.settings, "claude_api_key", "sk-ant-test"):
            result = await report_generator.generate_report(
                prediction="GLI", confidence=0.9,
                gli_prob=0.9, men_prob=0.05, met_prob=0.05,
                features=None,
            )
            mock_claude.assert_called_once()
            assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_fallback_on_llm_error(self):
        from rag import report_generator
        with patch.object(report_generator, "_call_claude", new=AsyncMock(side_effect=Exception("API down"))), \
             patch.object(report_generator.settings, "llm_backend", "claude"), \
             patch.object(report_generator.settings, "claude_api_key", "sk-ant-test"):
            result = await report_generator.generate_report(
                prediction="GLI", confidence=0.85,
                gli_prob=0.85, men_prob=0.1, met_prob=0.05,
                features=None,
            )
            assert "자동 보고서 생성 실패" in result or "촬영 정보" in result
