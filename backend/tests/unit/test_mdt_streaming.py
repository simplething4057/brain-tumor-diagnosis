"""
단위 테스트: run_mdt event_queue 스트리밍 프로토콜
- 이벤트가 올바른 순서와 구조로 큐에 쌓이는지 검증
- 에러 발생 시에도 complete 이벤트가 발송되는지 확인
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


def _make_mock_llm(response="전문의 의견입니다."):
    async def _mock(*args, **kwargs):
        return response
    return _mock


def _collect_events(kwargs=None, llm_response="전문의 의견"):
    """run_mdt 를 event_queue 모드로 실행하고 모든 이벤트를 리스트로 반환.
    외부 의존성(LLM, ChromaDB RAG)은 모두 모의(mock) 처리."""
    if kwargs is None:
        kwargs = SAMPLE_KWARGS

    async def _run():
        from services.mdt_agents import run_mdt
        queue = asyncio.Queue()
        with (
            patch("services.mdt_agents._call_llm", _make_mock_llm(llm_response)),
            patch("services.mdt_agents.vector_store") as mock_vs,
        ):
            mock_vs.query_specialty.return_value = "RAG 컨텍스트 모의"
            mock_vs.query.return_value = "RAG 컨텍스트 모의"
            await run_mdt(**kwargs, event_queue=queue)

        events = []
        while not queue.empty():
            events.append(await queue.get())
        return events

    return asyncio.run(_run())


class TestEventQueueEmitsPhases:
    def test_phase_events_are_emitted(self):
        events = _collect_events()
        phase_types = [e["type"] for e in events if e["type"] == "phase"]
        assert len(phase_types) >= 1, "phase 이벤트가 없음"

    def test_phase_sequence_contains_round1(self):
        events = _collect_events()
        phases = [e["phase"] for e in events if e["type"] == "phase"]
        assert "round1" in phases, "round1 phase 이벤트 없음"

    def test_phase_sequence_contains_round2(self):
        events = _collect_events()
        phases = [e["phase"] for e in events if e["type"] == "phase"]
        assert "round2" in phases, "round2 phase 이벤트 없음"

    def test_phase_sequence_contains_synthesis(self):
        events = _collect_events()
        phases = [e["phase"] for e in events if e["type"] == "phase"]
        assert "synthesis" in phases, "synthesis phase 이벤트 없음"


class TestEventQueueEmitsRound1:
    def test_all_four_agents_emit_round1(self):
        events = _collect_events()
        from services.mdt_agents import AGENTS
        r1_roles = {e["role"] for e in events if e["type"] == "round1"}
        expected = {a["role"] for a in AGENTS}
        assert r1_roles == expected, f"누락된 round1 역할: {expected - r1_roles}"

    def test_round1_event_has_required_fields(self):
        events = _collect_events()
        for e in events:
            if e["type"] == "round1":
                assert "role" in e, "round1 이벤트에 role 없음"
                assert "specialty" in e, "round1 이벤트에 specialty 없음"
                assert "text" in e, "round1 이벤트에 text 없음"
                assert isinstance(e["text"], str), "round1.text가 문자열이 아님"

    def test_round1_text_matches_llm_response(self):
        events = _collect_events(llm_response="테스트 응답 텍스트")
        r1_texts = [e["text"] for e in events if e["type"] == "round1"]
        assert all("테스트 응답 텍스트" in t for t in r1_texts)


class TestEventQueueEmitsRound2:
    def test_all_four_agents_emit_round2(self):
        events = _collect_events()
        from services.mdt_agents import AGENTS
        r2_roles = {e["role"] for e in events if e["type"] == "round2"}
        expected = {a["role"] for a in AGENTS}
        assert r2_roles == expected, f"누락된 round2 역할: {expected - r2_roles}"

    def test_round2_event_has_required_fields(self):
        events = _collect_events()
        for e in events:
            if e["type"] == "round2":
                assert "role" in e
                assert "specialty" in e
                assert "text" in e


class TestEventQueueComplete:
    def test_complete_event_is_last(self):
        events = _collect_events()
        # complete 이벤트가 마지막이어야 함
        last_typed = [e for e in events if e["type"] in ("complete", "error")]
        assert last_typed, "complete/error 이벤트가 없음"
        assert last_typed[-1]["type"] == "complete"

    def test_complete_event_has_mdt_report(self):
        events = _collect_events()
        complete_events = [e for e in events if e["type"] == "complete"]
        assert len(complete_events) == 1
        e = complete_events[0]
        assert "mdt_report" in e, "complete 이벤트에 mdt_report 없음"
        assert isinstance(e["mdt_report"], str)
        assert len(e["mdt_report"]) > 50

    def test_complete_event_has_opinions(self):
        events = _collect_events()
        complete_events = [e for e in events if e["type"] == "complete"]
        e = complete_events[0]
        assert "opinions" in e, "complete 이벤트에 opinions 없음"
        from services.mdt_agents import AGENTS
        expected_roles = {a["role"] for a in AGENTS}
        assert set(e["opinions"].keys()) == expected_roles


class TestEventQueueOrdering:
    def test_all_round1_before_first_round2(self):
        """Round1 이벤트 4개가 Round2 이벤트보다 먼저 나와야 함."""
        events = _collect_events()
        r1_indices = [i for i, e in enumerate(events) if e["type"] == "round1"]
        r2_indices = [i for i, e in enumerate(events) if e["type"] == "round2"]
        if r1_indices and r2_indices:
            assert max(r1_indices) < min(r2_indices), (
                "Round1 이벤트가 Round2 이전에 모두 완료되지 않음"
            )

    def test_complete_after_round2(self):
        """complete 이벤트는 모든 Round2 이후에 나와야 함."""
        events = _collect_events()
        r2_indices = [i for i, e in enumerate(events) if e["type"] == "round2"]
        complete_indices = [i for i, e in enumerate(events) if e["type"] == "complete"]
        if r2_indices and complete_indices:
            assert max(r2_indices) < complete_indices[0]

    def test_phase_round1_before_first_round1_event(self):
        """phase:round1 이벤트는 첫 번째 round1 이벤트보다 먼저 나와야 함."""
        events = _collect_events()
        phase_r1_idx  = next((i for i, e in enumerate(events)
                              if e["type"] == "phase" and e.get("phase") == "round1"), None)
        first_r1_idx  = next((i for i, e in enumerate(events)
                              if e["type"] == "round1"), None)
        if phase_r1_idx is not None and first_r1_idx is not None:
            assert phase_r1_idx < first_r1_idx


class TestEventQueueWithNoQueue:
    def test_run_mdt_without_queue_still_works(self):
        """event_queue=None (기본값)이어도 run_mdt가 정상 반환해야 함 (기존 동작 유지)."""
        from services.mdt_agents import run_mdt
        with (
            patch("services.mdt_agents._call_llm", _make_mock_llm()),
            patch("services.mdt_agents.vector_store") as mock_vs,
        ):
            mock_vs.query_specialty.return_value = "RAG 컨텍스트 모의"
            result = asyncio.run(run_mdt(**SAMPLE_KWARGS))  # event_queue 미전달
        assert "mdt_report" in result
        assert "opinions" in result


class TestEventQueueOnLLMFailure:
    def test_complete_emitted_even_if_some_agents_fail(self):
        """일부 에이전트가 실패해도 complete 이벤트는 발송되어야 함."""
        call_count = {"n": 0}

        async def _partial_fail(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("1번 에이전트 실패")
            return "정상 응답"

        async def _run():
            from services.mdt_agents import run_mdt
            queue = asyncio.Queue()
            with (
                patch("services.mdt_agents._call_llm", _partial_fail),
                patch("services.mdt_agents.vector_store") as mock_vs,
            ):
                mock_vs.query_specialty.return_value = "RAG 컨텍스트 모의"
                await run_mdt(**SAMPLE_KWARGS, event_queue=queue)
            events = []
            while not queue.empty():
                events.append(await queue.get())
            return events

        events = asyncio.run(_run())
        complete_events = [e for e in events if e["type"] == "complete"]
        assert len(complete_events) == 1, "에이전트 실패 시에도 complete 이벤트 필요"
