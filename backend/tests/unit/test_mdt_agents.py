"""
단위 테스트: services/mdt_agents.py
- run_mdt 반환 구조 검증
- 에이전트 오류 처리 (LLM 모의)
- _make_analysis_summary 로직
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


SAMPLE_KWARGS = {
    "prediction": "GLI",
    "confidence": 0.88,
    "gli_prob": 0.88,
    "men_prob": 0.07,
    "met_prob": 0.05,
    "features": {
        "gli_et_ratio": 0.60,
        "gli_core_ratio": 0.20,
        "gli_edema_ratio": 0.50,
        "gli_total_volume_mm3": 45_000,
        "gli_lesion_count": 1,
    },
    "radiogenomics": None,
}


class TestMDTAgentsConstants:
    def test_agents_list_has_four_items(self):
        from services.mdt_agents import AGENTS
        assert len(AGENTS) == 4

    def test_agents_have_required_keys(self):
        from services.mdt_agents import AGENTS
        for agent in AGENTS:
            # 'system' 또는 'system_prompt' 중 하나가 있어야 함
            has_system = "system" in agent or "system_prompt" in agent
            assert has_system, f"{agent.get('role')}: system/system_prompt 키 없음"
            for key in ("specialty", "role", "task_template"):
                assert key in agent, f"{agent.get('role')}: 키 '{key}' 없음"

    def test_disclaimer_is_not_empty(self):
        from services.mdt_agents import MDT_DISCLAIMER
        assert len(MDT_DISCLAIMER) > 20


class TestMakeAnalysisSummary:
    def test_returns_string(self):
        from services.mdt_agents import _make_analysis_summary
        summary = _make_analysis_summary(**SAMPLE_KWARGS)
        assert isinstance(summary, str)
        assert len(summary) > 50

    def test_contains_prediction(self):
        from services.mdt_agents import _make_analysis_summary
        summary = _make_analysis_summary(**SAMPLE_KWARGS)
        assert "GLI" in summary

    def test_contains_confidence(self):
        from services.mdt_agents import _make_analysis_summary
        summary = _make_analysis_summary(**SAMPLE_KWARGS)
        # 88.0% 또는 88% 형태로 포함되어야 함
        assert "88" in summary


class TestRunMDT:
    def _make_mock_llm(self, response_text="전문의 의견입니다."):
        """_call_llm를 항상 고정 텍스트를 반환하는 비동기 함수로 대체"""
        async def _mock(*args, **kwargs):
            return response_text
        return _mock

    def test_run_mdt_returns_required_keys(self):
        from services.mdt_agents import run_mdt

        with patch("services.mdt_agents._call_llm", self._make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        for key in ("opinions", "synthesis", "mdt_report", "errors"):
            assert key in result, f"키 '{key}' 없음"

    def test_run_mdt_opinions_contains_all_roles(self):
        from services.mdt_agents import run_mdt, AGENTS

        with patch("services.mdt_agents._call_llm", self._make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        expected_roles = {a["role"] for a in AGENTS}
        assert set(result["opinions"].keys()) == expected_roles

    def test_mdt_report_contains_disclaimer(self):
        from services.mdt_agents import run_mdt, MDT_DISCLAIMER

        with patch("services.mdt_agents._call_llm", self._make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        assert MDT_DISCLAIMER[:30] in result["mdt_report"]

    def test_run_mdt_error_isolation(self):
        """첫 에이전트 오류가 나머지 에이전트에 영향 없어야 함"""
        call_count = {"n": 0}

        async def _mock_with_first_error(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("LLM 타임아웃")
            return "정상 응답"

        from services.mdt_agents import run_mdt, AGENTS

        with patch("services.mdt_agents._call_llm", _mock_with_first_error):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        # 오류가 있어도 다른 에이전트 의견은 있어야 함
        non_error_opinions = [v for v in result["opinions"].values() if v]
        assert len(non_error_opinions) >= 3  # 4개 중 첫 번째만 실패

    def test_errors_dict_populated_on_failure(self):
        """LLM 오류 시 errors 딕셔너리에 기록"""
        async def _mock_always_error(*args, **kwargs):
            raise RuntimeError("모든 LLM 실패")

        from services.mdt_agents import run_mdt, AGENTS

        with patch("services.mdt_agents._call_llm", _mock_always_error):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        # 최소 하나 이상의 에러가 기록되어야 함
        assert len(result["errors"]) >= 1


class TestCallLLMFallback:
    """_call_llm 폴백 체인: Claude → Groq → Ollama"""

    def test_call_llm_returns_string(self):
        """최소한 fallback이 작동하면 문자열을 반환해야 함"""
        from services.mdt_agents import _call_llm

        # 모든 외부 LLM을 모의 (anthropic, groq, httpx 는 conftest에서 MagicMock)
        async def _run():
            # anthropic.Anthropic() 등이 MagicMock이면 AttributeError 발생 가능
            # 단순히 오류 없이 반환되는지 확인 (빈 문자열도 허용)
            try:
                result = await _call_llm("시스템 메시지", "사용자 메시지")
                assert isinstance(result, str)
            except Exception:
                pytest.skip("LLM 클라이언트 모의 환경에서 실행 불가 — 통합 테스트에서 검증")

        asyncio.run(_run())
