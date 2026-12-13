"""
단위 테스트: services/mdt_agents.py — 2라운드 토론 프로토콜 검증
"""
import asyncio
import pytest
from unittest.mock import patch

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


def _make_mock_llm(response="전문의 의견입니다.", call_log=None):
    async def _mock(*args, **kwargs):
        if call_log is not None:
            call_log.append(args)
        return response
    return _mock


class TestAgentRound2Templates:
    def test_all_agents_have_round2_template(self):
        from services.mdt_agents import AGENTS
        for agent in AGENTS:
            assert "round2_template" in agent, (
                f"{agent['role']}: round2_template 키 없음"
            )

    def test_round2_template_has_round1_placeholder(self):
        from services.mdt_agents import AGENTS
        for agent in AGENTS:
            tpl = agent["round2_template"]
            assert "{all_round1_opinions}" in tpl, (
                f"{agent['role']}: round2_template에 {{all_round1_opinions}} 없음"
            )

    def test_round2_template_mentions_specialty(self):
        from services.mdt_agents import AGENTS
        for agent in AGENTS:
            tpl = agent["round2_template"]
            # 전문과 이름이 round2 템플릿에 포함되어야 함
            assert agent["specialty"] in tpl, (
                f"{agent['role']}: round2_template에 전문과 이름 없음"
            )


class TestRunMDTV2Structure:
    def test_returns_round1_opinions(self):
        from services.mdt_agents import run_mdt
        with patch("services.mdt_agents._call_llm", _make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))
        assert "round1_opinions" in result

    def test_returns_round2_opinions(self):
        from services.mdt_agents import run_mdt
        with patch("services.mdt_agents._call_llm", _make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))
        assert "round2_opinions" in result

    def test_round1_and_round2_both_have_all_roles(self):
        from services.mdt_agents import run_mdt, AGENTS
        with patch("services.mdt_agents._call_llm", _make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        expected_roles = {a["role"] for a in AGENTS}
        assert set(result["round1_opinions"].keys()) == expected_roles
        assert set(result["round2_opinions"].keys()) == expected_roles

    def test_mdt_report_contains_round_markers(self):
        """최종 보고서에 1차 소견과 2차 토론 섹션이 있어야 한다."""
        from services.mdt_agents import run_mdt
        with patch("services.mdt_agents._call_llm", _make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        report = result["mdt_report"]
        assert "1차 소견" in report, "보고서에 '1차 소견' 섹션 없음"
        assert "2차 토론" in report, "보고서에 '2차 토론' 섹션 없음"

    def test_opinions_key_still_works_for_backward_compat(self):
        """기존 코드가 opinions를 사용할 경우를 위한 하위 호환성 확인."""
        from services.mdt_agents import run_mdt, AGENTS
        with patch("services.mdt_agents._call_llm", _make_mock_llm()):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        assert "opinions" in result
        expected_roles = {a["role"] for a in AGENTS}
        assert set(result["opinions"].keys()) == expected_roles

    def test_llm_called_enough_times_for_two_rounds(self):
        """Round1(4) + Round2(4) + Synthesis(1) = 최소 9회 LLM 호출."""
        call_log = []
        from services.mdt_agents import run_mdt, AGENTS
        with patch("services.mdt_agents._call_llm", _make_mock_llm(call_log=call_log)):
            asyncio.run(run_mdt(**SAMPLE_KWARGS))

        n_agents = len(AGENTS)
        expected_min = n_agents * 2 + 1  # Round1 + Round2 + Synthesis
        assert len(call_log) >= expected_min, (
            f"LLM 호출 횟수 {len(call_log)} < 예상 최소값 {expected_min}"
        )


class TestRunMDTV2ErrorIsolation:
    def test_round2_runs_even_if_round1_has_failures(self):
        """Round1에서 실패가 있어도 Round2가 실행되어야 한다."""
        call_count = {"n": 0}

        async def _mock_first_fails(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("1번째 에이전트 실패")
            return "정상 응답"

        from services.mdt_agents import run_mdt, AGENTS
        with patch("services.mdt_agents._call_llm", _mock_first_fails):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        # Round2 에이전트들은 모두 응답이 있어야 함
        success_r2 = [
            v for v in result["round2_opinions"].values()
            if "실패" not in v
        ]
        assert len(success_r2) >= len(AGENTS) - 1

    def test_errors_dict_has_round_prefix_for_round2_errors(self):
        """Round2 오류는 '{role}_r2' 키로 errors에 기록된다."""
        call_count = {"n": 0}
        n_agents = 4

        async def _mock_round2_fails(*args, **kwargs):
            call_count["n"] += 1
            # Round1(4번) + Synthesis 전 Round2 첫 번째만 실패
            if call_count["n"] == n_agents + 1:
                raise RuntimeError("Round2 첫 번째 실패")
            return "정상 응답"

        from services.mdt_agents import run_mdt
        with patch("services.mdt_agents._call_llm", _mock_round2_fails):
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))

        # _r2 접미사 에러가 기록되어야 함
        r2_errors = {k: v for k, v in result["errors"].items() if k.endswith("_r2")}
        assert len(r2_errors) >= 1


class TestBuildRound1Text:
    def test_format_contains_specialty_names(self):
        from services.mdt_agents import AGENTS, _build_round1_text
        opinions = {a["role"]: f"{a['specialty']} 소견 텍스트" for a in AGENTS}
        text = _build_round1_text(opinions)
        for agent in AGENTS:
            assert agent["specialty"] in text
