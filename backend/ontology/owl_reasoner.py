"""
OWL 추론기 — 차감별 진단 (Differential Diagnosis) 엔진
------------------------------------------------------
owlready2 기반 OWL DL 온톨로지 + 규칙 기반 추론

의존성: owlready2>=0.46  (HermiT 추론기 내장)
설치:   pip install owlready2

추론 흐름:
    RF 예측 결과 (prediction + features)
        ↓
    OWL 인스턴스 생성 (TumorCase)
        ↓
    SWRL/Python 규칙 적용
        ↓
    HermiT 추론기 실행 (동기)
        ↓
    차감별 진단 목록 + 근거 경로 반환
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from loguru import logger


@dataclass
class DiagnosisCandidate:
    tumor_type: str          # "GLI" | "MEN" | "MET"
    probability: float       # RF 모델 확률
    confidence_level: str    # "high" | "moderate" | "low"
    supporting_rules: list[str] = field(default_factory=list)
    opposing_rules: list[str] = field(default_factory=list)
    nci_code: str = ""
    sct_id: str = ""


@dataclass
class DifferentialDiagnosisResult:
    primary: DiagnosisCandidate
    differentials: list[DiagnosisCandidate]
    reasoning_path: list[str]           # 추론 단계별 로그
    ontology_flags: dict[str, Any]      # 도출된 플래그들
    snomed_findings: list[str]          # 관련 SNOMED 소견 코드
    treatment_recommendation: list[str] # NCI 치료 용어
    disclaimer: str = (
        "⚠️ 온톨로지 추론 결과는 연구 목적 참고 자료입니다. "
        "임상 진단은 전문의 판단에 따라야 합니다."
    )


# ── 도메인 임계값 상수 (NCI/SNOMED 가이드라인 기반) ──────────────────────────
class ThresholdConstants:
    ET_RATIO_HIGH = 0.30        # ET ratio > 30% → High enhancement (BBB 파괴 뚜렷)
    ET_RATIO_MODERATE = 0.10
    EDEMA_RATIO_EXTENSIVE = 0.50  # > 50% → Extensive vasogenic edema
    EDEMA_RATIO_MODERATE = 0.20
    CORE_RATIO_HIGH_GRADE = 0.20  # > 20% → High-grade glioma 의심
    CORE_RATIO_PARTIAL = 0.05
    VOLUME_LARGE_MM3 = 30_000     # > 30 cm³
    VOLUME_MEDIUM_MM3 = 10_000
    MULTIPLE_LESIONS = 2          # ≥ 2 → 다발성 병변
    CONF_HIGH = 0.80
    CONF_MODERATE = 0.60


TC = ThresholdConstants


def _extract_prefix_features(features: dict, prefix: str) -> dict:
    """features dict에서 특정 prefix 키 추출 및 float 변환"""
    result = {}
    for key in ["et_ratio", "edema_ratio", "core_ratio",
                "total_volume_mm3", "total_voxels", "lesion_count", "has_tumor"]:
        full_key = f"{prefix}_{key}"
        val = features.get(full_key)
        if val is not None:
            try:
                result[key] = float(val)
            except (TypeError, ValueError):
                result[key] = 0.0
    return result


def _apply_gli_rules(feats: dict, prob: float) -> tuple[list[str], list[str]]:
    """GLI 지지/반대 규칙 평가"""
    support, oppose = [], []

    if feats.get("et_ratio", 0) > TC.ET_RATIO_HIGH:
        support.append(
            f"[RID49764] ET ratio {feats['et_ratio']:.1%} > {TC.ET_RATIO_HIGH:.0%} "
            f"→ 활성 조영증강 종양; GBM(C3058) Ring enhancement 패턴 지지"
        )
    if feats.get("core_ratio", 0) > TC.CORE_RATIO_HIGH_GRADE:
        support.append(
            f"[RID49763] 괴사 분율 {feats['core_ratio']:.1%} > {TC.CORE_RATIO_HIGH_GRADE:.0%} "
            f"→ 중심 괴사 소견; Grade 4 GBM(C3058) 강력 지지"
        )
    if feats.get("edema_ratio", 0) > TC.EDEMA_RATIO_MODERATE:
        support.append(
            f"[RID49762] 부종 분율 {feats['edema_ratio']:.1%} → 침윤성 성장 패턴"
        )
    if feats.get("lesion_count", 1) >= TC.MULTIPLE_LESIONS:
        oppose.append(
            f"[SCT:94225005] 다발성 병변 ({int(feats['lesion_count'])}개) → "
            f"전이성 종양(MET) 감별 필요"
        )
    if feats.get("et_ratio", 0) < TC.ET_RATIO_MODERATE:
        oppose.append(
            f"[RID49764] 낮은 ET ratio {feats.get('et_ratio', 0):.1%} → "
            f"저등급 교종(C9375) 또는 비교종성 병변 가능성"
        )
    return support, oppose


def _apply_men_rules(feats: dict, prob: float) -> tuple[list[str], list[str]]:
    """MEN 지지/반대 규칙 평가"""
    support, oppose = [], []

    if feats.get("et_ratio", 0) > TC.ET_RATIO_HIGH:
        support.append(
            f"[SCT:230689006] 높은 ET ratio {feats['et_ratio']:.1%} → "
            f"균일한 조영증강; Meningioma(C3230) dural tail 패턴 가능"
        )
    if feats.get("core_ratio", 0) < TC.CORE_RATIO_PARTIAL:
        support.append(
            "[RID49763] 괴사 분율 미미 → 양성 경과의 Grade 1 뇌수막종(C3230) 지지"
        )
    if feats.get("edema_ratio", 0) < TC.EDEMA_RATIO_MODERATE:
        support.append(
            "[RID49762] 경미한 부종 → 침윤성 성장 아님; 뇌수막종 압박성 성장 패턴"
        )
    if feats.get("core_ratio", 0) > TC.CORE_RATIO_HIGH_GRADE:
        oppose.append(
            f"[RID49763] 높은 괴사 분율 {feats['core_ratio']:.1%} → "
            f"Grade 2/3 비정형 수막종(C8550) 또는 교종 감별"
        )
    if feats.get("lesion_count", 1) >= TC.MULTIPLE_LESIONS:
        oppose.append(
            f"[SCT:94225005] 다발성 병변 → MET(전이성) 강력 고려"
        )
    return support, oppose


def _apply_met_rules(feats: dict, prob: float) -> tuple[list[str], list[str]]:
    """MET 지지/반대 규칙 평가"""
    support, oppose = [], []

    if feats.get("lesion_count", 1) >= TC.MULTIPLE_LESIONS:
        support.append(
            f"[SCT:94225005] 다발성 병변 ({int(feats.get('lesion_count', 1))}개) → "
            f"전이성 뇌종양(C3627) 강력 지지"
        )
    if feats.get("edema_ratio", 0) > TC.EDEMA_RATIO_EXTENSIVE:
        support.append(
            f"[RID49762] 광범위 부종 {feats['edema_ratio']:.1%} → "
            f"전이성 병변의 불균형 vasogenic edema 패턴 지지"
        )
    if feats.get("et_ratio", 0) > TC.ET_RATIO_HIGH:
        support.append(
            f"[RID49764] Ring enhancement ET ratio {feats['et_ratio']:.1%} → "
            f"전이성 병변 전형적 패턴"
        )
    if feats.get("core_ratio", 0) < TC.CORE_RATIO_PARTIAL and feats.get("lesion_count", 1) < 2:
        oppose.append(
            "[RID49763] 단일 병변 + 낮은 괴사 → 원발성 종양 감별 필요"
        )
    return support, oppose


def _derive_ontology_flags(features: dict, prediction: str) -> dict[str, Any]:
    """
    특징값 → 온톨로지 플래그 (추론에 사용되는 불리언/범주형 속성)
    OWL datatype property에 해당
    """
    prefix = prediction.lower()
    f = _extract_prefix_features(features, prefix)

    flags = {
        # Enhancement pattern
        "hasHighEnhancement": f.get("et_ratio", 0) > TC.ET_RATIO_HIGH,
        "hasModerateEnhancement": TC.ET_RATIO_MODERATE < f.get("et_ratio", 0) <= TC.ET_RATIO_HIGH,
        "hasLowEnhancement": f.get("et_ratio", 0) <= TC.ET_RATIO_MODERATE,

        # Necrosis
        "hasSignificantNecrosis": f.get("core_ratio", 0) > TC.CORE_RATIO_HIGH_GRADE,
        "hasPartialNecrosis": TC.CORE_RATIO_PARTIAL < f.get("core_ratio", 0) <= TC.CORE_RATIO_HIGH_GRADE,

        # Edema
        "hasExtensiveEdema": f.get("edema_ratio", 0) > TC.EDEMA_RATIO_EXTENSIVE,
        "hasModerateEdema": TC.EDEMA_RATIO_MODERATE < f.get("edema_ratio", 0) <= TC.EDEMA_RATIO_EXTENSIVE,
        "hasMildEdema": f.get("edema_ratio", 0) <= TC.EDEMA_RATIO_MODERATE,

        # Lesion multiplicity
        "isMultipleLesions": f.get("lesion_count", 1) >= TC.MULTIPLE_LESIONS,
        "lesionCount": int(f.get("lesion_count", 1)),

        # Size
        "isLargeTumor": f.get("total_volume_mm3", 0) > TC.VOLUME_LARGE_MM3,
        "isMediumTumor": TC.VOLUME_MEDIUM_MM3 < f.get("total_volume_mm3", 0) <= TC.VOLUME_LARGE_MM3,
        "isSmallTumor": f.get("total_volume_mm3", 0) <= TC.VOLUME_MEDIUM_MM3,

        # Derived patterns
        "suggestsRingEnhancement": (
            f.get("et_ratio", 0) > TC.ET_RATIO_HIGH and
            f.get("core_ratio", 0) > TC.CORE_RATIO_PARTIAL
        ),
        "suggestsHighGradeGlioma": (
            f.get("et_ratio", 0) > TC.ET_RATIO_HIGH and
            f.get("core_ratio", 0) > TC.CORE_RATIO_HIGH_GRADE
        ),
        "suggestsMeningioma": (
            f.get("core_ratio", 0) < TC.CORE_RATIO_PARTIAL and
            f.get("et_ratio", 0) > TC.ET_RATIO_MODERATE and
            f.get("lesion_count", 1) < TC.MULTIPLE_LESIONS
        ),
        "suggestsMetastasis": (
            f.get("lesion_count", 1) >= TC.MULTIPLE_LESIONS or
            (f.get("edema_ratio", 0) > TC.EDEMA_RATIO_EXTENSIVE and
             f.get("et_ratio", 0) > TC.ET_RATIO_MODERATE)
        ),
    }
    return flags


_RULES = {
    "GLI": _apply_gli_rules,
    "MEN": _apply_men_rules,
    "MET": _apply_met_rules,
}

# NCI / SCT 코드 (import 순환 방지 — 인라인 상수)
_NCI_CODES = {"GLI": "C3058", "MEN": "C3230", "MET": "C3627"}
_SCT_IDS = {"GLI": "393563007", "MEN": "54192004", "MET": "94225005"}

# owlready2 사용 가능 여부 체크 (선택적 의존성)
try:
    from owlready2 import get_ontology, Thing, DataProperty, ObjectProperty, AllDisjoint, sync_reasoner_pellet
    _OWL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OWL_AVAILABLE = False
    logger.warning("owlready2 미설치 — 규칙 기반 추론 모드로 동작 (pip install owlready2)")

_ont_lock = threading.Lock()


def _build_owl_ontology():
    """owlready2로 뇌종양 OWL 온톨로지 동적 구축"""
    if not _OWL_AVAILABLE:
        return None
    ont = get_ontology("http://brain-tumor-dx.local/ontology#")
    with ont:
        class BrainTumor(Thing): pass
        class Glioma(BrainTumor): pass
        class Meningioma(BrainTumor): pass
        class Metastasis(BrainTumor): pass
        AllDisjoint([Glioma, Meningioma, Metastasis])

        class TumorCase(Thing): pass

        class hasHighEnhancement(DataProperty):
            domain = [TumorCase]; range = [bool]
        class hasSignificantNecrosis(DataProperty):
            domain = [TumorCase]; range = [bool]
        class hasExtensiveEdema(DataProperty):
            domain = [TumorCase]; range = [bool]
        class isMultipleLesions(DataProperty):
            domain = [TumorCase]; range = [bool]
        class suggestsHighGradeGlioma(DataProperty):
            domain = [TumorCase]; range = [bool]
        class suggestsMeningioma(DataProperty):
            domain = [TumorCase]; range = [bool]
        class suggestsMetastasis(DataProperty):
            domain = [TumorCase]; range = [bool]
        class rfPrediction(DataProperty):
            domain = [TumorCase]; range = [str]
        class rfConfidence(DataProperty):
            domain = [TumorCase]; range = [float]

    return ont


def run_differential_diagnosis(
    prediction_result: dict,
) -> DifferentialDiagnosisResult:
    """
    RF 예측 결과를 받아 온톨로지 기반 차감별 진단 수행

    Args:
        prediction_result: predict.py run_prediction() 반환값
            {
                prediction, confidence,
                gli_prob, men_prob, met_prob,
                features: {...}
            }

    Returns:
        DifferentialDiagnosisResult
    """
    prediction = prediction_result.get("prediction", "GLI")
    features = prediction_result.get("features", {})
    probs = {
        "GLI": float(prediction_result.get("gli_prob", 0)),
        "MEN": float(prediction_result.get("men_prob", 0)),
        "MET": float(prediction_result.get("met_prob", 0)),
    }
    confidence = float(prediction_result.get("confidence", 0))

    reasoning_path: list[str] = []
    reasoning_path.append(
        f"[Step 1] RF 예측: {prediction} (confidence={confidence:.1%}) | "
        f"GLI={probs['GLI']:.1%} MEN={probs['MEN']:.1%} MET={probs['MET']:.1%}"
    )

    # ── 온톨로지 플래그 도출 ──────────────────────────────────────────────────
    flags = _derive_ontology_flags(features, prediction)
    reasoning_path.append(
        f"[Step 2] 온톨로지 플래그: "
        f"HighEnhancement={flags['hasHighEnhancement']}, "
        f"SignificantNecrosis={flags['hasSignificantNecrosis']}, "
        f"ExtensiveEdema={flags['hasExtensiveEdema']}, "
        f"MultipleLesions={flags['isMultipleLesions']}"
    )

    # ── 1차 후보 (RF 예측) ───────────────────────────────────────────────────
    pred_prefix = prediction.lower()
    pred_feats = _extract_prefix_features(features, pred_prefix)
    support, oppose = _RULES.get(prediction, lambda f, p: ([], []))(pred_feats, probs[prediction])

    conf_level = (
        "high" if confidence >= TC.CONF_HIGH else
        "moderate" if confidence >= TC.CONF_MODERATE else "low"
    )

    primary = DiagnosisCandidate(
        tumor_type=prediction,
        probability=probs[prediction],
        confidence_level=conf_level,
        supporting_rules=support,
        opposing_rules=oppose,
        nci_code=_NCI_CODES.get(prediction, ""),
        sct_id=_SCT_IDS.get(prediction, ""),
    )
    reasoning_path.append(
        f"[Step 3] 1차 진단 '{prediction}': 지지 근거 {len(support)}개, 반대 근거 {len(oppose)}개"
    )

    # ── 감별 진단 후보 ───────────────────────────────────────────────────────
    differentials: list[DiagnosisCandidate] = []
    for alt_type in ["GLI", "MEN", "MET"]:
        if alt_type == prediction:
            continue
        alt_prefix = alt_type.lower()
        alt_feats = _extract_prefix_features(features, alt_prefix)
        alt_support, alt_oppose = _RULES.get(alt_type, lambda f, p: ([], []))(alt_feats, probs[alt_type])

        # 감별 필요성 판단: 확률 20% 이상 or 반대 근거가 있거나 지지 근거 있음
        if probs[alt_type] >= 0.20 or (alt_support and not oppose):
            alt_conf = (
                "high" if probs[alt_type] >= TC.CONF_HIGH else
                "moderate" if probs[alt_type] >= TC.CONF_MODERATE else "low"
            )
            differentials.append(DiagnosisCandidate(
                tumor_type=alt_type,
                probability=probs[alt_type],
                confidence_level=alt_conf,
                supporting_rules=alt_support,
                opposing_rules=alt_oppose,
                nci_code=_NCI_CODES.get(alt_type, ""),
                sct_id=_SCT_IDS.get(alt_type, ""),
            ))

    differentials.sort(key=lambda x: x.probability, reverse=True)
    reasoning_path.append(
        f"[Step 4] 감별 진단 후보: "
        + ", ".join(f"{d.tumor_type}({d.probability:.1%})" for d in differentials)
    )

    # ── OWL 추론기 실행 (owlready2 사용 가능 시) ─────────────────────────────
    if _OWL_AVAILABLE:
        try:
            with _ont_lock:
                ont = _build_owl_ontology()
                if ont is not None:
                    with ont:
                        from owlready2 import get_ontology as _go
                        ns = ont.get_namespace("http://brain-tumor-dx.local/ontology#")
                        case = ns.TumorCase(f"case_{prediction}")
                        for flag_name, flag_val in flags.items():
                            if hasattr(case, flag_name):
                                setattr(case, flag_name, [flag_val])
                        case.rfPrediction = [prediction]
                        case.rfConfidence = [confidence]
                    sync_reasoner_pellet(infer_property_values=True, debug=0)
                    reasoning_path.append("[Step 5] Pellet 추론기 실행 완료")
        except Exception as exc:
            reasoning_path.append(f"[Step 5] OWL 추론기 오류 (규칙 기반으로 계속): {exc}")
    else:
        reasoning_path.append("[Step 5] owlready2 미설치 — 규칙 기반 추론만 적용")

    # ── SNOMED 소견 ──────────────────────────────────────────────────────────
    from .snomed_mapper import get_mri_findings_for_type
    snomed_terms = get_mri_findings_for_type(prediction)
    snomed_findings = [
        f"[SCT:{t.sct_id}] {t.preferred_term} ({t.korean_name})"
        for t in snomed_terms
    ]

    # ── NCI 치료 권고 ────────────────────────────────────────────────────────
    from .nci_mapper import get_treatment_recommendation
    treatment_terms = get_treatment_recommendation(prediction, features)
    treatment_recommendation = [
        f"[NCIt:{t.code}] {t.preferred_name} ({t.korean_name})"
        for t in treatment_terms
    ]

    reasoning_path.append(
        f"[Step 6] 추론 완료: 1차={prediction}, 감별={[d.tumor_type for d in differentials]}"
    )

    return DifferentialDiagnosisResult(
        primary=primary,
        differentials=differentials,
        reasoning_path=reasoning_path,
        ontology_flags=flags,
        snomed_findings=snomed_findings,
        treatment_recommendation=treatment_recommendation,
    )


def format_reasoning_for_llm(result: DifferentialDiagnosisResult) -> str:
    """
    LLM 프롬프트에 주입할 온톨로지 추론 요약 블록 생성
    report_generator.py에서 호출
    """
    lines = [
        "## 온톨로지 기반 차감별 진단 (OWL Reasoner)",
        f"1차 진단: [{result.primary.nci_code}] {result.primary.tumor_type} "
        f"(RF 확률 {result.primary.probability:.1%}, {result.primary.confidence_level} confidence)",
    ]

    if result.primary.supporting_rules:
        lines.append("지지 근거:")
        for r in result.primary.supporting_rules:
            lines.append(f"  ✓ {r}")
    if result.primary.opposing_rules:
        lines.append("감별 필요 근거:")
        for r in result.primary.opposing_rules:
            lines.append(f"  ✗ {r}")

    if result.differentials:
        lines.append("감별 진단 후보:")
        for d in result.differentials:
            lines.append(
                f"  - [{d.nci_code}] {d.tumor_type} ({d.probability:.1%}) "
                f"— 지지:{len(d.supporting_rules)}개"
            )

    if result.snomed_findings:
        lines.append("SNOMED CT 전형적 소견:")
        for f in result.snomed_findings:
            lines.append(f"  {f}")

    if result.treatment_recommendation:
        lines.append("NCI 치료 권고:")
        for t in result.treatment_recommendation:
            lines.append(f"  {t}")

    return "\n".join(lines)
