"""
NCI Thesaurus (NCIt) 매핑
--------------------------
출처: https://ncithesaurus.nci.nih.gov  — NCI/NIH 발행, 무료 공개 도메인
버전: NCIt 24.08e

종양 아형, 임상 용어, 분자마커, 치료 용어 → NCIt C-code
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NCITerm:
    code: str              # e.g. "C3058"
    preferred_name: str
    korean_name: str
    synonyms: tuple[str, ...] = field(default_factory=tuple)
    definition: str = ""
    parent_code: str = ""  # 계층 관계


# ── 종양 아형 ────────────────────────────────────────────────────────────────
NCI_TUMOR_CODES: dict[str, NCITerm] = {
    # --- GLI (Glioma family) ---
    "GLI": NCITerm(
        code="C3058",
        preferred_name="Glioma",
        korean_name="신경교종",
        synonyms=("Glial Tumor", "Gliomatous Tumor"),
        definition="신경 아교 세포에서 기원하는 뇌 원발성 종양의 총칭",
    ),
    "GBM": NCITerm(
        code="C3058",
        preferred_name="Glioblastoma",
        korean_name="교모세포종 (GBM, Grade 4)",
        synonyms=("GBM", "Glioblastoma Multiforme"),
        definition="WHO Grade 4 고등급 교종; IDH-wildtype에서 예후 가장 불량",
        parent_code="C3058",
    ),
    "LGG": NCITerm(
        code="C9375",
        preferred_name="Low-Grade Glioma",
        korean_name="저등급 교종 (Grade 2)",
        synonyms=("LGG", "Diffuse Glioma Grade 2"),
        parent_code="C3058",
    ),
    # --- MEN (Meningioma family) ---
    "MEN": NCITerm(
        code="C3230",
        preferred_name="Meningioma",
        korean_name="뇌수막종",
        synonyms=("Meningeal Tumor", "Leptomeningeal Meningioma"),
        definition="경막(meninges)에서 기원; WHO Grade 1 대부분, 양성 경과",
    ),
    "MEN_G2": NCITerm(
        code="C8550",
        preferred_name="Atypical Meningioma",
        korean_name="비정형 뇌수막종 (Grade 2)",
        parent_code="C3230",
    ),
    "MEN_G3": NCITerm(
        code="C8551",
        preferred_name="Anaplastic Meningioma",
        korean_name="역형성 뇌수막종 (Grade 3)",
        parent_code="C3230",
    ),
    # --- MET (Metastasis) ---
    "MET": NCITerm(
        code="C3627",
        preferred_name="Metastatic Brain Tumor",
        korean_name="전이성 뇌종양",
        synonyms=("Brain Metastasis", "Secondary Brain Neoplasm", "BM"),
        definition="전신 원발암에서 혈행성 전파된 뇌 내 전이성 병변",
    ),
}

# ── 분자/유전 마커 ───────────────────────────────────────────────────────────
NCI_MOLECULAR_MARKERS: dict[str, NCITerm] = {
    "IDH_mutation": NCITerm(
        code="C101916",
        preferred_name="IDH Gene Mutation",
        korean_name="IDH 유전자 돌연변이",
        definition="IDH1/IDH2 돌연변이; 저등급 교종·이차성 GBM에서 흔함, 예후 양호",
    ),
    "MGMT_methylation": NCITerm(
        code="C94626",
        preferred_name="MGMT Gene Methylation",
        korean_name="MGMT 유전자 메틸화",
        definition="MGMT 프로모터 메틸화 → TMZ 감수성 증가; GBM 치료 반응 예측 마커",
    ),
    "1p19q_codeletion": NCITerm(
        code="C36341",
        preferred_name="1p/19q Chromosomal Codeletion",
        korean_name="1p/19q 공동결실",
        definition="희소돌기아교종에서 특징적; IDH 돌연변이와 함께 WHO 2021 진단 기준",
    ),
    "TERT_mutation": NCITerm(
        code="C82589",
        preferred_name="TERT Promoter Mutation",
        korean_name="TERT 프로모터 돌연변이",
        definition="GBM(IDH-wildtype)과 희소돌기아교종에서 흔함",
    ),
    "EGFR_amplification": NCITerm(
        code="C17272",
        preferred_name="EGFR Gene Amplification",
        korean_name="EGFR 유전자 증폭",
        definition="IDH-wildtype GBM에서 흔한 분자적 특징; targeted therapy 대상",
    ),
}

# ── MRI 시퀀스 ───────────────────────────────────────────────────────────────
NCI_MRI_SEQUENCES: dict[str, NCITerm] = {
    "T1c": NCITerm(
        code="C5215",
        preferred_name="T1-Weighted Contrast-Enhanced MRI",
        korean_name="T1 조영증강 MRI",
    ),
    "T2": NCITerm(
        code="C5214",
        preferred_name="T2-Weighted MRI",
        korean_name="T2 강조 MRI",
    ),
    "FLAIR": NCITerm(
        code="C98291",
        preferred_name="Fluid-Attenuated Inversion Recovery MRI",
        korean_name="FLAIR MRI",
    ),
    "Gadolinium": NCITerm(
        code="C12219",
        preferred_name="Gadolinium",
        korean_name="가돌리늄 조영제",
        definition="MRI 조영제; BBB 파괴 부위에서 T1c 신호 증강",
    ),
}

# ── 치료 ────────────────────────────────────────────────────────────────────
NCI_TREATMENT: dict[str, NCITerm] = {
    "TMZ": NCITerm(
        code="C1733",
        preferred_name="Temozolomide",
        korean_name="테모졸로마이드 (TMZ)",
        definition="GBM 1차 화학요법; MGMT 메틸화 시 더 효과적",
    ),
    "SRS": NCITerm(
        code="C15340",
        preferred_name="Stereotactic Radiosurgery",
        korean_name="정위 방사선 수술 (SRS, 감마나이프)",
        definition="고선량 단회 방사선 치료; 소형 뇌 전이암·뇌수막종에 적용",
    ),
    "WBRT": NCITerm(
        code="C15264",
        preferred_name="Whole Brain Radiation Therapy",
        korean_name="전뇌 방사선 치료 (WBRT)",
        definition="다발성 뇌 전이 시 적용; SRS 불가 시 대안",
    ),
    "GTR": NCITerm(
        code="C15229",
        preferred_name="Gross Total Resection",
        korean_name="전절제술 (GTR)",
        definition="육안적 종양 전체 제거; 교종·수막종의 1차 치료",
    ),
    "STR": NCITerm(
        code="C15229",
        preferred_name="Subtotal Resection",
        korean_name="부분절제술 (STR)",
        definition="기능 부위 근접 시 불완전 절제",
    ),
}

# ── 임상 소견 ────────────────────────────────────────────────────────────────
NCI_CLINICAL_FINDINGS: dict[str, NCITerm] = {
    "BBB": NCITerm(
        code="C38757",
        preferred_name="Blood-Brain Barrier",
        korean_name="혈뇌장벽 (BBB)",
        definition="중추신경계를 혈액으로부터 분리하는 선택적 장벽; 종양 신생혈관에서 파괴",
    ),
    "ring_enhancement": NCITerm(
        code="C13187",
        preferred_name="Ring-Enhancing Lesion",
        korean_name="Ring enhancement 병변",
        definition="중심 괴사 주위를 조영증강이 고리 모양으로 둘러싼 패턴",
    ),
    "mass_effect": NCITerm(
        code="C26726",
        preferred_name="Mass Effect",
        korean_name="종괴 효과 (Mass effect)",
        definition="종양에 의한 주변 뇌 구조 압박 및 변위",
    ),
    "brain_herniation": NCITerm(
        code="C34479",
        preferred_name="Brain Herniation",
        korean_name="뇌 탈출 (Herniation)",
        definition="두개내압 상승으로 뇌 조직이 경막 절흔을 통해 밀려나는 응급 상태",
    ),
}


def get_tumor_code(tumor_type: str) -> NCITerm | None:
    """'GLI', 'MEN', 'MET' → NCITerm"""
    return NCI_TUMOR_CODES.get(tumor_type.upper())


def get_treatment_recommendation(tumor_type: str, features: dict) -> list[NCITerm]:
    """
    종양 유형 + 특징값 기반 치료 권고 NCITerm 목록 반환
    (온톨로지 추론 보조 함수; owl_reasoner.py에서 호출)
    """
    recs = []
    prefix = tumor_type.lower()
    et_ratio = float(features.get(f"{prefix}_et_ratio", 0) or 0)
    volume = float(features.get(f"{prefix}_total_volume_mm3", 0) or 0)
    lesions = int(features.get(f"{prefix}_lesion_count", 1) or 1)

    if tumor_type == "GLI":
        recs.append(NCI_TREATMENT["GTR"])
        recs.append(NCI_TREATMENT["TMZ"])
        if et_ratio > 0.3:
            recs.append(NCI_TREATMENT["SRS"])

    elif tumor_type == "MEN":
        if volume > 30_000:  # 30 cm³
            recs.append(NCI_TREATMENT["GTR"])
        else:
            recs.append(NCI_TREATMENT["STR"])
        recs.append(NCI_TREATMENT["SRS"])

    elif tumor_type == "MET":
        if lesions <= 3:
            recs.append(NCI_TREATMENT["SRS"])
        else:
            recs.append(NCI_TREATMENT["WBRT"])

    return recs


def format_oncology_context(tumor_type: str) -> str:
    """LLM 프롬프트 주입용 NCI 용어 컨텍스트 블록 생성"""
    term = get_tumor_code(tumor_type)
    if not term:
        return ""
    lines = [
        f"[NCIt {term.code}] {term.preferred_name} ({term.korean_name})",
        f"정의: {term.definition}",
    ]
    # 관련 분자마커
    marker_map = {
        "GLI": ["IDH_mutation", "MGMT_methylation", "TERT_mutation"],
        "MEN": [],
        "MET": ["EGFR_amplification"],
    }
    markers = marker_map.get(tumor_type, [])
    if markers:
        lines.append("관련 분자마커:")
        for m in markers:
            t = NCI_MOLECULAR_MARKERS.get(m)
            if t:
                lines.append(f"  - [{t.code}] {t.preferred_name}: {t.definition}")
    return "\n".join(lines)
