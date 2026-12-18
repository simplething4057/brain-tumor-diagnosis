"""
다학제 협진(MDT) 멀티 에이전트 오케스트레이션 — 2라운드 토론 프로토콜 + RAG

프로토콜:
  Round 1 — 4명의 전문의가 (방사선 소견 보고서 + 전공별 RAG 가이드라인)을 참조하여
            독립적으로 1차 소견 작성
  Round 2 — 각 전문의가 나머지 3명의 1차 소견을 검토하고 동의/반론/보완 의견 추가
  Synthesis — MDT 코디네이터가 RAG 가이드라인 참고 하에 두 라운드 전체를 종합하여
              최종 치료 계획 작성

전공별 RAG:
  - 신경방사선과 → brain_tumor_rag 메인 컬렉션 (영상 기준, RANO)
  - 신경외과 → mdt_neurosurgery (수술 접근법, 절제 원칙)
  - 방사선종양학과 → mdt_radiation_oncology (RT 프로토콜, 선량)
  - 신경종양내과 → mdt_neuro_oncology (항암 프로토콜, 임상시험)
"""
from __future__ import annotations

import asyncio

from loguru import logger
from core.config import settings
from rag.vector_store import vector_store

# ── LLM 클라이언트 싱글턴 ─────────────────────────────────────────────────────
# _call_llm()이 9회(Round1×4 + Round2×4 + Synthesis×1) 호출되므로
# 클라이언트를 한 번만 생성하여 재사용.
_anthropic_client = None
_groq_client = None


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic as _anthropic
        _anthropic_client = _anthropic.AsyncAnthropic(api_key=settings.claude_api_key)
    return _anthropic_client


def _get_groq_client(max_tokens: int):
    """Groq 클라이언트는 max_tokens가 달라질 수 있어 temperature 고정 싱글턴."""
    from langchain_groq import ChatGroq
    return ChatGroq(
        api_key=settings.groq_api_key,
        model_name="llama3-70b-8192",
        temperature=0.3,
        max_tokens=max_tokens,
    )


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
            "뇌 MRI AI 분석 결과와 방사선 소견 보고서를 검토하여 "
            "근거 기반 영상 소견을 작성하고 감별 진단 목록을 제시합니다. "
            "한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 방사선 소견 보고서와 AI 분석 결과, 임상 가이드라인을 참고하여 "
            "신경방사선과 1차 소견을 작성하십시오.\n\n"
            "## 방사선 소견 보고서 (AI 사전 생성)\n{radiology_report}\n\n"
            "## AI 정량 분석 요약\n{analysis_summary}\n\n"
            "## 근거 기반 가이드라인\n{rag_context}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 주요 영상 소견 (크기, 위치, 조영 패턴, 주변 부종)\n"
            "2. 감별 진단 목록 (가능성 순으로 3가지, 가이드라인 근거 포함)\n"
            "3. 추가 필요 영상 검사 권고 (고급 MRI 시퀀스 포함)\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합과 방사선 소견 핵심 요약입니다.\n\n"
            "## 방사선 소견 핵심 (참고)\n{report_summary}\n\n"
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
            "뇌종양 수술 적응증과 계획을 근거 기반 가이드라인에 따라 평가합니다. "
            "한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 방사선 소견 보고서와 AI 분석 결과, 수술 가이드라인을 참고하여 "
            "신경외과 1차 소견을 작성하십시오.\n\n"
            "## 방사선 소견 보고서\n{radiology_report}\n\n"
            "## AI 정량 분석 요약\n{analysis_summary}\n\n"
            "## 수술 가이드라인 (RAG)\n{rag_context}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 수술 적응증 여부 (수술 vs 보존적 치료, 가이드라인 근거)\n"
            "2. 권고 수술 접근법 및 절제 목표 (최대 안전 절제 / Simpson grading 등)\n"
            "3. 수술 위험도 및 특수 고려사항 (기능 영역 근접성, 각성 수술 필요성 등)\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합과 방사선 소견 핵심 요약입니다.\n\n"
            "## 방사선 소견 핵심 (참고)\n{report_summary}\n\n"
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
            "뇌종양 방사선 치료 계획을 근거 기반 프로토콜에 따라 수립합니다. "
            "한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 방사선 소견 보고서와 AI 분석 결과, RT 가이드라인을 참고하여 "
            "방사선종양학과 1차 소견을 작성하십시오.\n\n"
            "## 방사선 소견 보고서\n{radiology_report}\n\n"
            "## AI 정량 분석 요약\n{analysis_summary}\n\n"
            "## 방사선 치료 가이드라인 (RAG)\n{rag_context}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 방사선 치료 적응증 및 시기 (수술 전/후/단독, 가이드라인 근거)\n"
            "2. 표적 범위 및 선량 계획 (GTV/CTV/PTV 전략, IMRT/SRS 여부)\n"
            "3. 권고 선량 처방 (총선량/분할수 프로토콜, OAR 보호 고려)\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합과 방사선 소견 핵심 요약입니다.\n\n"
            "## 방사선 소견 핵심 (참고)\n{report_summary}\n\n"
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
            "뇌종양 항암 치료 계획 및 예후를 근거 기반 가이드라인에 따라 평가합니다. "
            "한국어로만 작성하십시오."
        ),
        "task_template": (
            "다음 방사선 소견 보고서와 AI 분석 결과, 항암 가이드라인을 참고하여 "
            "신경종양내과 1차 소견을 작성하십시오.\n\n"
            "## 방사선 소견 보고서\n{radiology_report}\n\n"
            "## AI 정량 분석 요약\n{analysis_summary}\n\n"
            "## 항암 치료 가이드라인 (RAG)\n{rag_context}\n\n"
            "## 작성 항목 (각 항목 2-3문장)\n"
            "1. 1차 항암 프로토콜 권고 (약제명·일정, 분자 마커 고려)\n"
            "2. 예후 추정 및 추적 관찰 계획 (분자 지표 기반)\n"
            "3. 임상시험 참여 고려 가능성 (관련 표적 치료제 포함)\n\n"
            "간결하게 작성하십시오 (전체 200단어 이내)."
        ),
        "round2_template": (
            "다음은 MDT 1차 소견 종합과 방사선 소견 핵심 요약입니다.\n\n"
            "## 방사선 소견 핵심 (참고)\n{report_summary}\n\n"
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
    "다음은 다학제 협진 2라운드 전체 토론 내용과 가이드라인입니다. "
    "이를 종합하여 최종 치료 계획을 작성하십시오.\n\n"
    "## AI 분석 요약\n{analysis_summary}\n\n"
    "## 방사선 소견 보고서\n{radiology_report}\n\n"
    "## 근거 기반 치료 가이드라인 (RAG)\n{rag_context}\n\n"
    "## 1차 소견\n{all_round1_opinions}\n\n"
    "## 2차 토론 (상호 검토)\n{all_round2_opinions}\n\n"
    "## 작성 항목 (각 항목 반드시 완전히 작성, 항목당 2-3문장 이내 간결하게)\n"
    "**[최종 진단 및 종합 소견]**\n"
    "(종양 유형, 예상 등급, 핵심 영상 특징 — 2문장 이내)\n\n"
    "**[권고 치료 계획]**\n"
    "(1순위 치료법과 목적, 후속 단계 — 2-3문장 이내. 세부 프로토콜 목록 금지)\n\n"
    "**[다학제팀 종합 의견]**\n"
    "(치료 목표, 추적 관찰 주기, 추가 협의 사항 — 2문장 이내)\n\n"
    "⚠️ 각 항목 헤더([...])를 반드시 포함하고, 3개 항목 모두 작성 후 종료하십시오.\n"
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


def _strip_report_disclaimer(text: str) -> str:
    """방사선 소견 보고서에 붙어 있는 AI 면책 조항 제거 (MDT 프롬프트 노이즈 방지)."""
    if not text:
        return text
    # report_generator.py 의 AI_DISCLAIMER 는 '\n\n---\n⚠️' 로 시작
    idx = text.rfind("\n\n---\n")
    return text[:idx].strip() if idx != -1 else text.strip()


def _extract_report_summary(report: str, max_chars: int = 400) -> str:
    """Round 2용 방사선 소견 핵심 요약 추출 (MRI 소견 + 결론 섹션, 400자 이내)."""
    if not report or report.startswith("(방사선 소견 보고서"):
        return report
    # MRI 소견과 결론 섹션만 추출
    summary_parts: list[str] = []
    for marker in ("**[MRI 소견]**", "**[결론]**"):
        start = report.find(marker)
        if start == -1:
            continue
        end = report.find("\n\n**[", start + len(marker))
        chunk = report[start : end if end != -1 else start + 300].strip()
        summary_parts.append(chunk)
    summary = "\n\n".join(summary_parts) if summary_parts else report[:max_chars]
    return summary[:max_chars] + ("…" if len(summary) > max_chars else "")


def _build_specialty_query(
    role: str,
    prediction: str,
    radiogenomics: dict | None = None,
) -> str:
    """전공별 RAG 쿼리 문자열 생성 (분자 마커 반영)."""
    base = f"{prediction} brain tumor"

    # 고신뢰 분자 마커를 쿼리에 추가 — 더 정밀한 문서 검색
    mol_hints: list[str] = []
    if radiogenomics:
        grade = radiogenomics.get("grade_estimate", "")
        if grade:
            mol_hints.append(grade.replace(" ", "_"))
        for m in radiogenomics.get("molecular_estimates", []):
            if float(m.get("probability", 0)) >= 0.6:
                mol_hints.append(m["marker"].replace(" ", "_"))
    mol_str = " ".join(mol_hints)

    if role == "radiology":
        return (
            f"{base} {mol_str} MRI imaging criteria differential diagnosis "
            "RANO response assessment advanced sequences pseudoprogression"
        ).strip()
    if role == "neurosurgery":
        return (
            f"{base} {mol_str} surgical resection approach craniotomy "
            "safe margins neuronavigation awake surgery extent of resection"
        ).strip()
    if role == "radiation_oncology":
        return (
            f"{base} {mol_str} radiotherapy protocol dose fractionation "
            "SRS IMRT GTV CTV OAR treatment planning"
        ).strip()
    if role == "neuro_oncology":
        return (
            f"{base} {mol_str} chemotherapy temozolomide targeted therapy "
            "clinical trial prognosis molecular marker MGMT IDH"
        ).strip()
    # synthesis: 모든 전공을 아우르는 광범위 쿼리
    return (
        f"{base} {mol_str} treatment guideline multidisciplinary MDT "
        "surgery chemotherapy radiotherapy combined modality prognosis"
    ).strip()


async def _call_llm(system: str, user_prompt: str, max_tokens: int = 700) -> str:
    """LLM 호출 — Claude → Groq → Ollama 순서로 시도 (클라이언트 싱글턴 재사용)."""
    if settings.claude_api_key and settings.llm_backend in ("claude", "auto"):
        try:
            client = _get_anthropic_client()
            msg = await client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return msg.content[0].text.strip()
        except Exception as e:
            logger.warning(f"Claude 호출 실패, Groq 시도: {e}")

    if settings.groq_api_key:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            llm = _get_groq_client(max_tokens)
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
                    "options": {"temperature": 0.3, "num_predict": max_tokens},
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
    radiology_report: str | None = None,
    event_queue: asyncio.Queue | None = None,
) -> dict:
    """
    2라운드 MDT 토론 프로토콜 실행 (전공별 RAG + 방사선 소견 보고서 통합).

    Round 1: 4개 전문과 → 방사선 소견 보고서 + 전공별 RAG 가이드라인 참조하여 독립 소견
    Round 2: 4개 전문과 → 타 전문과 1차 소견 검토 후 동의·반론·보완
    Synthesis: MDT 코디네이터 → RAG 가이드라인 참고 + 두 라운드 종합 치료 계획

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
    async def _emit(event: dict) -> None:
        """이벤트를 큐에 전송 — 스트리밍 모드에서만 활성화."""
        if event_queue is not None:
            await event_queue.put(event)

    analysis_summary = _make_analysis_summary(
        prediction, confidence, gli_prob, men_prob, met_prob, features, radiogenomics
    )

    # ── 온톨로지 추론: MDT 분석 요약에 차감별 진단 컨텍스트 주입 ──────────────
    differential_diagnosis: dict = {}
    try:
        from ontology.ontology_manager import ontology_manager
        prediction_stub = {
            "prediction": prediction,
            "confidence": confidence,
            "gli_prob": gli_prob,
            "men_prob": men_prob,
            "met_prob": met_prob,
            "features": features or {},
        }
        differential_diagnosis = ontology_manager.get_differential_summary(prediction_stub)
        # analysis_summary에 주요 온톨로지 소견 추가 (각 에이전트 프롬프트에 자동 포함)
        if differential_diagnosis and "primary" in differential_diagnosis:
            primary = differential_diagnosis["primary"]
            nci_code = primary.get("nci_code", "")
            sct_id   = primary.get("sct_id", "")
            supporting = primary.get("supporting_rules", [])
            opposing   = primary.get("opposing_rules", [])
            ont_lines  = [
                "",
                "## 온톨로지 추론 (RadLex / NCI Thesaurus / SNOMED CT)",
                f"- 1차 진단: [{nci_code}] {prediction} (SCT:{sct_id})",
            ]
            if supporting:
                ont_lines.append("- 지지 근거: " + "; ".join(supporting[:2]))
            if opposing:
                ont_lines.append("- 감별 주의: " + "; ".join(opposing[:2]))
            diffs = differential_diagnosis.get("differentials", [])
            if diffs:
                diff_str = ", ".join(
                    f"{d['tumor_type']}({d.get('probability', 0):.0%})"
                    for d in diffs
                )
                ont_lines.append(f"- 감별 후보: {diff_str}")
            treatments = differential_diagnosis.get("treatment_recommendation", [])
            if treatments:
                ont_lines.append("- NCI 치료 권고: " + ", ".join(treatments[:2]))
            analysis_summary += "\n".join(ont_lines)
        logger.info(f"[MDT-Ontology] 온톨로지 추론 완료 — {prediction} 차감별진단 주입")
    except Exception as _ont_err:
        logger.warning(f"[MDT-Ontology] 온톨로지 추론 실패 (MDT 계속): {_ont_err}")

    # Disclaimer 제거 후 프롬프트에 주입 (노이즈 방지)
    report_section = (
        _strip_report_disclaimer(radiology_report)
        if radiology_report
        else "(방사선 소견 보고서 미생성 — AI 정량 분석 결과 참고)"
    )
    # Round 2용 방사선 소견 핵심 요약 (MRI 소견 + 결론 섹션만, 300자 이내)
    report_summary = _extract_report_summary(report_section)

    round1: dict[str, str] = {}
    round2: dict[str, str] = {}
    errors: dict[str, str] = {}

    await _emit({'type': 'phase', 'phase': 'rag', 'message': 'RAG 가이드라인 조회 중...'})

    # ── Round 1 사전 준비: 전공별 RAG 일괄 조회 (asyncio.gather 전에 동기 완료) ──
    # SentenceTransformer.encode()는 CPU-bound 동기 함수 — gather 내부에서 호출하면
    # 이벤트 루프가 차단됨. 사전 배치로 LLM 호출만 병렬화.
    logger.info("MDT Round 1 전공별 RAG 사전 조회")
    rag_contexts: dict[str, str] = {}
    for agent in AGENTS:
        role = agent["role"]
        rag_query = _build_specialty_query(role, prediction, radiogenomics)
        rag_docs = vector_store.query_specialty(role, rag_query, n_results=2)
        rag_contexts[role] = (
            "\n\n---\n\n".join(rag_docs) if rag_docs else "(가이드라인 참고문헌 없음)"
        )
        logger.info(f"  RAG 사전 조회: {agent['specialty']} ({len(rag_docs)}건)")

    # ── Round 1: 사전 조회된 RAG + 방사선 소견 → 독립적 1차 소견 (4개 동시) ──
    logger.info("MDT Round 1 시작 — LLM 병렬 호출")
    await _emit({'type': 'phase', 'phase': 'round1', 'message': 'Round 1: 1차 소견 생성 중...'})

    async def _r1(agent: dict) -> tuple[str, str]:
        role = agent["role"]
        prompt = agent["task_template"].format(
            analysis_summary=analysis_summary,
            rag_context=rag_contexts[role],
            radiology_report=report_section,
        )
        logger.info(f"  Round1 LLM: {agent['specialty']}")
        try:
            text = await _call_llm(agent["system"], prompt, max_tokens=700)
            await _emit({'type': 'round1', 'role': role, 'specialty': agent['specialty'], 'text': text})
            return role, text
        except Exception as e:
            logger.error(f"  Round1 {agent['specialty']} 실패: {e}")
            errors[role] = str(e)
            return role, f"[{agent['specialty']} 1차 소견 생성 실패]"

    r1_results = await asyncio.gather(*[_r1(a) for a in AGENTS])
    round1 = dict(r1_results)

    # ── Round 2: 상호 검토 (4개 전문과 동시 호출) ────────────────────────────
    logger.info("MDT Round 2 시작 — 상호 소견 병렬 검토")
    await _emit({'type': 'phase', 'phase': 'round2', 'message': 'Round 2: 상호 검토 중...'})
    all_round1_text = _build_round1_text(round1)

    async def _r2(agent: dict) -> tuple[str, str]:
        role = agent["role"]
        prompt = agent["round2_template"].format(
            all_round1_opinions=all_round1_text,
            report_summary=report_summary,
        )
        logger.info(f"  Round2 LLM: {agent['specialty']}")
        try:
            text = await _call_llm(agent["system"], prompt, max_tokens=600)
            await _emit({'type': 'round2', 'role': role, 'specialty': agent['specialty'], 'text': text})
            return role, text
        except Exception as e:
            logger.error(f"  Round2 {agent['specialty']} 실패: {e}")
            errors.setdefault(f"{role}_r2", str(e))
            return role, f"[{agent['specialty']} 2차 토론 생성 실패]"

    r2_results = await asyncio.gather(*[_r2(a) for a in AGENTS])
    round2 = dict(r2_results)

    await _emit({'type': 'phase', 'phase': 'synthesis', 'message': '최종 종합 치료 계획 작성 중...'})

    # ── Synthesis: 단일 임베딩으로 메인 + 전공별 컬렉션 통합 RAG ───────────────
    # query_synthesis()가 encode() 1회로 4개 컬렉션 조회 (이전 대비 encode 3회 절감)
    logger.info("MDT Synthesis — 통합 RAG 조회 (메인 + 전공별 컬렉션, encode ×1)")
    all_round2_text = "\n\n".join(
        f"### {a['specialty']} (2차)\n{round2[a['role']]}"
        for a in AGENTS
        if a["role"] in round2
    )
    synth_rag_query = _build_specialty_query("synthesis", prediction, radiogenomics)
    synth_docs = vector_store.query_synthesis(
        synth_rag_query, n_results_main=2, n_results_specialty=1
    )
    synth_rag_context = "\n\n---\n\n".join(synth_docs) if synth_docs else "(가이드라인 없음)"
    logger.info(f"  Synthesis RAG: {len(synth_docs)}건 (메인+전공)")

    synthesis_prompt = MDT_SYNTHESIS_TEMPLATE.format(
        analysis_summary=analysis_summary,
        radiology_report=report_section,
        rag_context=synth_rag_context,
        all_round1_opinions=all_round1_text,
        all_round2_opinions=all_round2_text,
    )
    synthesis_system = (
        "당신은 다학제 종양위원회(MDT) 코디네이터입니다. "
        "2라운드 토론과 가이드라인을 종합하여 최종 통합 치료 계획을 작성합니다. "
        "이견이 있었다면 그 내용도 반영하십시오. 한국어로만 작성하십시오."
    )
    try:
        synthesis = await _call_llm(synthesis_system, synthesis_prompt, max_tokens=2000)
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

    await _emit({
        'type': 'complete',
        'mdt_report': mdt_report,
        'opinions': round1,
        'round2_opinions': round2,
        'differential_diagnosis': differential_diagnosis,
    })

    return {
        "opinions": round1,          # 하위 호환: 기존 코드가 opinions를 참조할 경우
        "round1_opinions": round1,
        "round2_opinions": round2,
        "synthesis": synthesis,
        "mdt_report": mdt_report,
        "errors": errors,
        "differential_diagnosis": differential_diagnosis,
    }
