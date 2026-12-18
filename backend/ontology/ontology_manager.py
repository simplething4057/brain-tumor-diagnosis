"""
온톨로지 통합 매니저
--------------------
RadLex / NCI Thesaurus / SNOMED CT / OWL 추론기를 단일 인터페이스로 통합

사용 예:
    from ontology.ontology_manager import OntologyManager

    manager = OntologyManager()
    enriched = manager.enrich_prediction_result(result)
    llm_ctx  = manager.build_llm_context(result)
"""
from __future__ import annotations

from loguru import logger

from .radlex_mapper import annotate_features, RADLEX_TUMOR_REGIONS, RADLEX_MRI_SEQUENCES
from .nci_mapper import (
    get_tumor_code, format_oncology_context,
    NCI_TUMOR_CODES, NCI_MOLECULAR_MARKERS,
)
from .snomed_mapper import (
    get_tumor_sct, format_snomed_annotation,
    get_mri_findings_for_type, SNOMED_CLINICAL_TERMS,
)
from .owl_reasoner import run_differential_diagnosis, format_reasoning_for_llm


class OntologyManager:
    """
    온톨로지 통합 싱글턴 클래스
    - predict.py 결과에 RadLex/NCI/SNOMED 주석 추가
    - OWL 추론기 호출
    - LLM 프롬프트용 컨텍스트 블록 생성
    """

    def enrich_prediction_result(self, result: dict) -> dict:
        """
        predict.py 반환 dict에 온톨로지 주석 계층 추가

        Returns:
            result + {
                "ontology": {
                    "radlex_features": {...},
                    "nci": {...},
                    "snomed": {...},
                    "differential_diagnosis": DifferentialDiagnosisResult,
                }
            }
        """
        prediction = result.get("prediction", "GLI")
        features = result.get("features") or {}

        # 1. RadLex feature 주석
        radlex_annotated = annotate_features(features)

        # 2. NCI Thesaurus 종양 코드
        nci_term = get_tumor_code(prediction)
        nci_info = {
            "code": nci_term.code if nci_term else "",
            "preferred_name": nci_term.preferred_name if nci_term else "",
            "korean_name": nci_term.korean_name if nci_term else "",
            "definition": nci_term.definition if nci_term else "",
        }

        # 3. SNOMED CT 종양 코드 + MRI 소견
        sct_term = get_tumor_sct(prediction)
        sct_findings = get_mri_findings_for_type(prediction)
        snomed_info = {
            "sct_id": sct_term.sct_id if sct_term else "",
            "preferred_term": sct_term.preferred_term if sct_term else "",
            "korean_name": sct_term.korean_name if sct_term else "",
            "typical_findings": [
                {"sct_id": f.sct_id, "term": f.preferred_term, "korean": f.korean_name}
                for f in sct_findings
            ],
        }

        # 4. OWL 추론기 — 차감별 진단
        try:
            diff_dx = run_differential_diagnosis(result)
        except Exception as exc:
            logger.warning(f"OWL 추론기 오류: {exc}")
            diff_dx = None

        enriched = {
            **result,
            "ontology": {
                "radlex_features": radlex_annotated,
                "nci": nci_info,
                "snomed": snomed_info,
                "differential_diagnosis": diff_dx,
            },
        }
        logger.info(
            f"[Ontology] {prediction} 주석 완료 — "
            f"RadLex {len(radlex_annotated)}개 특징, "
            f"NCI {nci_info['code']}, "
            f"SCT {snomed_info['sct_id']}"
        )
        return enriched

    def build_llm_context(self, result: dict) -> str:
        """
        report_generator.py REPORT_PROMPT_TEMPLATE에 주입할
        온톨로지 컨텍스트 블록 생성

        Returns:
            멀티라인 문자열 (프롬프트 {ontology_context} 슬롯)
        """
        prediction = result.get("prediction", "GLI")
        features = result.get("features") or {}

        sections = []

        # NCI Thesaurus 블록
        nci_ctx = format_oncology_context(prediction)
        if nci_ctx:
            sections.append("### NCI Thesaurus 종양 분류\n" + nci_ctx)

        # SNOMED CT 블록
        sct_ctx = format_snomed_annotation(prediction)
        if sct_ctx:
            sections.append("### SNOMED CT 임상 용어\n" + sct_ctx)

        # RadLex MRI 시퀀스 참조
        sections.append(
            "### RadLex MRI 시퀀스 참조\n"
            + "\n".join(
                f"[{v.rid}] {v.label_ko} ({v.label_en})"
                for v in RADLEX_MRI_SEQUENCES.values()
            )
        )

        # OWL 추론 결과
        try:
            diff_dx = run_differential_diagnosis(result)
            owl_ctx = format_reasoning_for_llm(diff_dx)
            sections.append(owl_ctx)
        except Exception as exc:
            logger.warning(f"OWL 추론 컨텍스트 생성 오류: {exc}")

        return "\n\n".join(sections)

    def get_differential_summary(self, result: dict) -> dict:
        """
        API 응답용 간략 차감별 진단 요약
        (ontology_routes.py에서 사용)
        """
        try:
            diff_dx = run_differential_diagnosis(result)
            return {
                "primary": {
                    "tumor_type": diff_dx.primary.tumor_type,
                    "probability": diff_dx.primary.probability,
                    "confidence_level": diff_dx.primary.confidence_level,
                    "nci_code": diff_dx.primary.nci_code,
                    "sct_id": diff_dx.primary.sct_id,
                    "supporting_rules": diff_dx.primary.supporting_rules,
                    "opposing_rules": diff_dx.primary.opposing_rules,
                },
                "differentials": [
                    {
                        "tumor_type": d.tumor_type,
                        "probability": d.probability,
                        "confidence_level": d.confidence_level,
                        "nci_code": d.nci_code,
                        "sct_id": d.sct_id,
                        "supporting_rules": d.supporting_rules,
                    }
                    for d in diff_dx.differentials
                ],
                "ontology_flags": diff_dx.ontology_flags,
                "reasoning_path": diff_dx.reasoning_path,
                "snomed_findings": diff_dx.snomed_findings,
                "treatment_recommendation": diff_dx.treatment_recommendation,
                "disclaimer": diff_dx.disclaimer,
            }
        except Exception as exc:
            logger.error(f"차감별 진단 오류: {exc}")
            return {"error": str(exc)}


# 싱글턴 인스턴스
ontology_manager = OntologyManager()
