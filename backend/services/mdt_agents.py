"""
다학제 협진(MDT) 멀티 에이전트 오케스트레이션 — 2라운드 토론 프로토콜

프로토콜:
  Round 1 — 4명의 전문의가 AI 분석 결과만 보고 독립적으로 1차 소견 작성
  Round 2 — 각 전문의가 나머지 3명의 1차 소견을 검토하고 동의/반론/보완 의견 추가
  Synthesis — MDT 코디네이터가 두 라운드 전체를 종합하여 최종 치료 계획 작성

이 2라운드 구조는 실제 MDT 회의(1차 발표 → 상호 토론 → 결론)를 모사합니다.
"""
from __future__ import annotations

import asyncio

from loguru import logger
from core.config import settings

MDT_DISCLAIMER = (
    "\n\n---\n"
    "⚠️ **[AI 다학제 협진 보고서 — 임상 사용 금지]** "
    "이 보고서는 연구 목적으로 AI 에이전트가 자동 생성한 참고 자료입니다. "
    "실제 치료 결정은 반드시 각 전문 의사의 판단에 따라야 합니다."
)

# ── 에이전트 정의 ──────────────────────────────────────────────────────────────

AGENTS = [
    {
        "specialty": "신경방사선과",
        "role": "radiology",
        "system": (
            "당신은 대한민국 상급종합병원의 신경방사선과 전문의입니다. "
            "뇌 MRI AI 분석 결과를 바탕으로 영상 소견을 작성하고 감별 진단 목록을 제시합니다. "
            "한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 AI 분석 결과를 바탕으로 신경방사선과 1차 소견을 작성하십시오.\n\n"
            "## AI 분석 결과\n{analysis_summary}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 주요 영상 소견 (크기, 위치, 조영 패턴, 주변 부종)\n"
            "2. 감별 진단 목록 (가능성 순으로 3가지)\n"
            "3. 추가 필요 영상 검사 권고\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합입니다.\n\n"
            "## 1차 소견 종합\n{all_round1_opinions}\n\n"
            "당신은 **신경방사선과** 전문의입니다. "
            "타 전문과의 소견을 검토하고 아래 항목을 작성하십시오 (각 1-2문장, 전체 150단어 이내):\n\n"
            "1. **동의하는 의견**: 다른 전문과 소견 중 가장 중요한 점\n"
            "2. **보완 또는 이견**: 영상의학 관점에서 추가·수정이 필요한 사항\n"
            "3. **최우선 강조**: 이 환자의 영상 판독에서 가장 주목해야 할 1가지\n\n"
            "한국어로만 작성하십시오."
        ),
    },
    {
        "specialty": "신경외과",
        "role": "neurosurgery",
        "system": (
            "당신은 대한민국 상급종합병원의 신경외과 전문의입니다. "
            "뇌종양 수술 적응증과 계획을 평가합니다. 한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 정보를 바탕으로 신경외과 1차 소견을 작성하십시오.\n\n"
            "## AI 분석 결과\n{analysis_summary}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 수술 적응증 여부 (수술 vs 보존적 치료)\n"
            "2. 권고 수술 접근법 및 절제 목표 (최대 안전 절제 등)\n"
            "3. 수술 위험도 및 고려 사항 (기능 영역 근접성 등)\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합입니다.\n\n"
            "## 1차 소견 종합\n{all_round1_opinions}\n\n"
            "당신은 **신경외과** 전문의입니다. "
            "타 전문과의 소견을 검토하고 아래 항목을 작성하십시오 (각 1-2문장, 전체 150단어 이내):\n\n"
            "1. **동의하는 의견**: 다른 전문과 소견 중 수술 계획에 영향을 주는 중요한 점\n"
            "2. **보완 또는 이견**: 신경외과 관점에서 추가·수정이 필요한 사항\n"
            "3. **최우선 강조**: 수술 결정에서 가장 중요한 1가지 판단 기준\n\n"
            "한국어로만 작성하십시오."
        ),
    },
    {
        "specialty": "방사선종양학과",
        "role": "radiation_oncology",
        "system": (
            "당신은 대한민국 상급종합병원의 방사선종양학과 전문의입니다. "
            "뇌종양 방사선 치료 계획을 수립합니다. 한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 정보를 바탕으로 방사선종양학과 1차 소견을 작성하십시오.\n\n"
            "## AI 분석 결과\n{analysis_summary}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 방사선 치료 적응증 (수술 전/후/단독)\n"
            "2. 조사 범위 개요 (GTV 추정, 마진 전략)\n"
            "3. 권고 선량 처방 (총선량/분할수 프로토콜)\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합입니다.\n\n"
            "## 1차 소견 종합\n{all_round1_opinions}\n\n"
            "당신은 **방사선종양학과** 전문의입니다. "
            "타 전문과의 소견을 검토하고 아래 항목을 작성하십시오 (각 1-2문장, 전체 150단어 이내):\n\n"
            "1. **동의하는 의견**: 방사선 치료 계획에 영향을 주는 타 전문과의 중요한 견해\n"
            "2. **보완 또는 이견**: 방사선종양학 관점에서 추가·수정이 필요한 사항\n"
            "3. **최우선 강조**: 방사선 치료 계획에서 가장 중요한 1가지 고려사항\n\n"
            "한국어로만 작성하십시오."
        ),
    },
    {
        "specialty": "신경종양내과",
        "role": "neuro_oncology",
        "system": (
            "당신은 대한민국 상급종합병원의 신경종양내과 전문의입니다. "
            "뇌종양 항암 치료 계획 및 예후를 평가합니다. 한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 정보를 바탕으로 신경종양내과 1차 소견을 작성하십시오.\n\n"
            "## AI 분석 결과\n{analysis_summary}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 1차 항암 프로토콜 권고 (약제명·일정)\n"
            "2. 예후 추정 및 추적 관찰 계획\n"
            "3. 임상시험 참여 고려 가능성\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합입니다.\n\n"
            "## 1차 소견 종합\n{all_round1_opinions}\n\n"
            "당신은 **신경종양내과** 전문의입니다. "
            "타 전문과의 소견을 검토하고 아래 항목을 작성하십시오 (각 1-2문장, 전체 150단어 이내):\n\n"
            "1. **동의하는 의견**: 항암 치료 계획에 영향을 주는 타 전문과의 중요한 견해\n"
            "2. **보완 또는 이견**: 신경종양내과 관점에서 추가·수정이 필요한 사항\n"
            "3. **최우선 강조**: 이 환자의 전신 치료에서 가장 중요한 1가지\n\n"
            "한국어로만 작성하십시오."
        ),
    },
]

MDT_SYNTHESIS_TEMPLATE = (
    "다음은 다학제 협진 2라운드 전체 토론 내용입니다. 이를 종합하여 최종 치료 계획을 작성하십시오.\n\n"
    "## AI 분석 요약\n{analysis_summary}\n\n"
    "## 1차 소견\n{all_round1_opinions}\n\n"
    "## 2차 토론 (상호 검토)\n{all_round2_opinions}\n\n"
    "## 작성 항목\n"
    "**[최종 진단 및 종합 소견]**\n"
    "(종양 유형, 예상 등급, 핵심 영상 특징 2-3문장)\n\n"
    "**[권고 치료 계획]**\n"
    "(1순위 치료법, 순서, 각 단계의 목적 — 3-4문장. 토론에서 나온 이견이 있다면 반영)\n\n"
    "**[다학제팀 종합 의견]**\n"
    "(치료 목표, 예상 경과, 추적 관찰 주기, 추가 협의 필요 사항 — 2-3문장)\n\n"
    "한국어로만 작성하십시오."
)


def _make_analysis_summary(
    prediction: str,
    confidence: float,
    gli_prob: float,
    men_prob: float,
    met_prob: float,
    features: dict | None,
    radiogenomics: dict | None,
) -> str:
    prefix = prediction.lower()
    feats = features or {}
    vol_ml = float(feats.get(f"{prefix}_total_volume_mm3", 0) or 0) / 1000
    et     = float(feats.get(f"{prefix}_et_ratio", 0) or 0)
    core   = float(feats.get(f"{prefix}_core_ratio", 0) or 0)
    edema  = float(feats.get(f"{prefix}_edema_ratio", 0) or 0)
    lesions = int(feats.get(f"{prefix}_lesion_count", 1) or 1)

    lines = [
        f"- 예측 종양 유형: **{prediction}** (신뢰도 {confidence:.1%})",
        f"  GLI {gli_prob:.1%} / MEN {men_prob:.1%} / MET {met_prob:.1%}",
        f"- 종양 부피: {vol_ml:.1f} ml",
        f"- 조영 증강 분율: {et:.1%}",
        f"- 주변 부종 분율: {edema:.1%}",
        f"- 괴사 분율: {core:.1%}",
        f"- 병변 수: {lesions}개",
    ]

    if radiogenomics:
        lines.append(f"- WHO 등급 추정: {radiogenomics.get('grade_estimate', 'N/A')}")
        for m in radiogenomics.get("molecular_estimates", []):
            lines.append(
                f"- {m['marker']}: {m['prediction']} "
                f"(p={m['probability']:.2f}, {m['confidence_band']} 신뢰도)"
            )

    return "\n".join(lines)


async def _call_llm(system: str, user_prompt: str) -> str:
    """LLM 호출 — Claude → Groq → Ollama 순서로 시도."""
    if settings.claude_api_key and settings.llm_backend in ("claude", "auto"):
        try:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=settings.claude_api_key)
            msg = await client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=600,
                system=system,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return msg.content[0].text.strip()
        except Exception as e:
            logger.warning(f"Claude 호출 실패, Groq 시도: {e}")

    if settings.groq_api_key:
        try:
            from langchain_groq import ChatGroq
            from langchain_core.messages import HumanMessage, SystemMessage
            llm = ChatGroq(
                api_key=settings.groq_api_key,
                model_name="llama3-70b-8192",
                temperature=0.3,
                max_tokens=600,
            )
            msgs = [SystemMessage(content=system), HumanMessage(content=user_prompt)]
            msg = await llm.ainvoke(msgs)
            return msg.content.strip()
        except Exception as e:
            logger.warning(f"Groq 호출 실패, Ollama 시도: {e}")

    try:
        import httpx
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.ollama_model,
                    "system": system,
                    "prompt": user_prompt,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": 600},
                },
            )
            resp.raise_for_status()
            return resp.json()["response"].strip()
    except Exception as e:
        logger.error(f"모든 LLM 호출 실패: {e}")
        raise RuntimeError(f"LLM 호출 실패: {e}") from e


def _build_round1_text(opinions: dict[str, str]) -> str:
    """Round 1 소견을 전문과 이름 포함 텍스트로 조합."""
    return "\n\n".join(
        f"### {a['specialty']}\n{opinions[a['role']]}"
        for a in AGENTS
        if a["role"] in opinions
    ) or "(1차 소견 없음)"


async def run_mdt(
    prediction: str,
    confidence: float,
    gli_prob: float,
    men_prob: float,
    met_prob: float,
    features: dict | None,
    radiogenomics: dict | None = None,
) -> dict:
    """
    2라운드 MDT 토론 프로토콜 실행.

    Round 1: 4개 전문과 → 독립적 초기 소견 (AI 분석 결과만 참고)
    Round 2: 4개 전문과 → 타 전문과 1차 소견 검토 후 동의·반론·보완
    Synthesis: MDT 코디네이터 → 두 라운드 종합 치료 계획

    반환:
        {
            "opinions": {role: round1_text},          # 하위 호환용
            "round1_opinions": {role: text},
            "round2_opinions": {role: text},
            "synthesis": str,
            "mdt_report": str,
            "errors": {role: error_msg},
        }
    """
    analysis_summary = _make_analysis_summary(
        prediction, confidence, gli_prob, men_prob, met_prob, features, radiogenomics
    )

    round1: dict[str, str] = {}
    round2: dict[str, str] = {}
    errors: dict[str, str] = {}

    # ── Round 1: 독립적 1차 소견 (4개 전문과 동시 호출) ──────────────────────
    logger.info("MDT Round 1 시작 — 4개 전문과 병렬 독립 소견")

    async def _r1(agent: dict) -> tuple[str, str]:
        role = agent["role"]
        prompt = agent["task_template"].format(analysis_summary=analysis_summary)
        logger.info(f"  Round1 호출: {agent['specialty']}")
        try:
            return role, await _call_llm(agent["system"], prompt)
        except Exception as e:
            logger.error(f"  Round1 {agent['specialty']} 실패: {e}")
            errors[role] = str(e)
            return role, f"[{agent['specialty']} 1차 소견 생성 실패]"

    r1_results = await asyncio.gather(*[_r1(a) for a in AGENTS])
    round1 = dict(r1_results)

    # ── Round 2: 상호 검토 (4개 전문과 동시 호출) ────────────────────────────
    logger.info("MDT Round 2 시작 — 상호 소견 병렬 검토")
    all_round1_text = _build_round1_text(round1)

    async def _r2(agent: dict) -> tuple[str, str]:
        role = agent["role"]
        prompt = agent["round2_template"].format(all_round1_opinions=all_round1_text)
        logger.info(f"  Round2 호출: {agent['specialty']}")
        try:
            return role, await _call_llm(agent["system"], prompt)
        except Exception as e:
            logger.error(f"  Round2 {agent['specialty']} 실패: {e}")
            errors.setdefault(f"{role}_r2", str(e))
            return role, f"[{agent['specialty']} 2차 토론 생성 실패]"

    r2_results = await asyncio.gather(*[_r2(a) for a in AGENTS])
    round2 = dict(r2_results)

    # ── Synthesis: 2라운드 종합 ───────────────────────────────────────────────
    logger.info("MDT 최종 종합 보고서 생성")
    all_round2_text = "\n\n".join(
        f"### {a['specialty']} (2차)\n{round2[a['role']]}"
        for a in AGENTS
        if a["role"] in round2
    )
    synthesis_prompt = MDT_SYNTHESIS_TEMPLATE.format(
        analysis_summary=analysis_summary,
        all_round1_opinions=all_round1_text,
        all_round2_opinions=all_round2_text,
    )
    synthesis_system = (
        "당신은 다학제 종양위원회(MDT) 코디네이터입니다. "
        "2라운드 토론을 거친 각 전문의의 의견을 종합하여 최종 통합 치료 계획을 작성합니다. "
        "이견이 있었다면 그 내용도 반영하십시오. 한국어로만 작성하십시오."
    )
    try:
        synthesis = await _call_llm(synthesis_system, synthesis_prompt)
    except Exception as e:
        logger.error(f"MDT 통합 보고서 생성 실패: {e}")
        synthesis = f"[통합 보고서 생성 실패: {e}]"

    # ── 전체 MDT 보고서 조립 ──────────────────────────────────────────────────
    parts = ["# 다학제 협진(MDT) 보고서\n"]

    parts.append("## 📋 1차 소견")
    for agent in AGENTS:
        parts.append(f"### [{agent['specialty']}]\n{round1[agent['role']]}")

    parts.append("---\n## 🔄 2차 토론 (상호 검토)")
    for agent in AGENTS:
        parts.append(f"### [{agent['specialty']} — 검토 의견]\n{round2[agent['role']]}")

    parts.append("---\n## ✅ 최종 종합 치료 계획")
    parts.append(synthesis)

    mdt_report = "\n\n".join(parts) + MDT_DISCLAIMER

    return {
        "opinions": round1,          # 하위 호환: 기존 코드가 opinions를 참조할 경우
        "round1_opinions": round1,
        "round2_opinions": round2,
        "synthesis": synthesis,
        "mdt_report": mdt_report,
        "errors": errors,
    }
