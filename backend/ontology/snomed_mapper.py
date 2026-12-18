"""
SNOMED CT (Systematized Nomenclature of Medicine – Clinical Terms) 매핑
----------------------------------------------------------------------
출처: SNOMED International — https://www.snomed.org
라이선스: Affiliate License (비상업적 개인 사용 무료, 등록 필요)
           한국: 보건복지부 산하 기관 → 국가 멤버 무료 사용 가능
버전: SNOMED CT International Edition 2024-01-31

사용 용어: 뇌종양 임상 진단 및 MRI 소견 관련 핵심 SCT 코드
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SNOMEDTerm:
    sct_id: str           # 18자리 SNOMED CT Concept ID
    fsn: str              # Fully Specified Name
    preferred_term: str   # Preferred Term (짧은 이름)
    korean_name: str
    semantic_tag: str     # (disorder), (finding), (procedure) 등
    synonyms: tuple[str, ...] = field(default_factory=tuple)


# ── 종양 진단 (disorder) ──────────────────────────────────────────────────────
SNOMED_TUMORS: dict[str, SNOMEDTerm] = {
    "GLI": SNOMEDTerm(
        sct_id="393563007",
        fsn="Malignant glioma (disorder)",
        preferred_term="Malignant glioma",
        korean_name="악성 신경교종",
        semantic_tag="disorder",
        synonyms=("Malignant glial tumor", "High-grade glioma"),
    ),
    "GBM": SNOMEDTerm(
        sct_id="393542000",
        fsn="Glioblastoma multiforme (disorder)",
        preferred_term="Glioblastoma multiforme",
        korean_name="교모세포종",
        semantic_tag="disorder",
        synonyms=("GBM", "Grade IV astrocytoma"),
    ),
    "LGG": SNOMEDTerm(
        sct_id="413448000",
        fsn="Diffuse low-grade glioma (disorder)",
        preferred_term="Diffuse low-grade glioma",
        korean_name="미만성 저등급 교종",
        semantic_tag="disorder",
    ),
    "MEN": SNOMEDTerm(
        sct_id="54192004",
        fsn="Meningioma (disorder)",
        preferred_term="Meningioma",
        korean_name="뇌수막종",
        semantic_tag="disorder",
        synonyms=("Meningeal tumor", "Leptomeningeal meningioma"),
    ),
    "MET": SNOMEDTerm(
        sct_id="94225005",
        fsn="Secondary malignant neoplasm of brain (disorder)",
        preferred_term="Secondary malignant neoplasm of brain",
        korean_name="뇌 이차성 악성 신생물 (전이성 뇌종양)",
        semantic_tag="disorder",
        synonyms=("Brain metastasis", "Metastatic brain tumor"),
    ),
}

# ── 임상 소견 (finding / morphology) ─────────────────────────────────────────
SNOMED_CLINICAL_TERMS: dict[str, SNOMEDTerm] = {
    "BBB_disruption": SNOMEDTerm(
        sct_id="24522009",
        fsn="Blood-brain barrier (body structure)",
        preferred_term="Blood-brain barrier",
        korean_name="혈뇌장벽 (BBB)",
        semantic_tag="body structure",
        synonyms=("BBB", "Hematoencephalic barrier"),
    ),
    "ring_enhancing": SNOMEDTerm(
        sct_id="416940007",
        fsn="Ring-enhancing lesion on MRI (finding)",
        preferred_term="Ring-enhancing lesion on MRI",
        korean_name="MRI Ring enhancement 병변",
        semantic_tag="finding",
    ),
    "gadolinium_enhancement": SNOMEDTerm(
        sct_id="230689006",
        fsn="Gadolinium enhancement (finding)",
        preferred_term="Gadolinium enhancement",
        korean_name="가돌리늄 조영증강",
        semantic_tag="finding",
    ),
    "brain_edema": SNOMEDTerm(
        sct_id="2032001",
        fsn="Cerebral edema (disorder)",
        preferred_term="Cerebral edema",
        korean_name="뇌부종",
        semantic_tag="disorder",
        synonyms=("Brain edema", "Peritumoral edema"),
    ),
    "mass_effect": SNOMEDTerm(
        sct_id="414798001",
        fsn="Intracranial mass effect (finding)",
        preferred_term="Intracranial mass effect",
        korean_name="두개내 종괴 효과",
        semantic_tag="finding",
    ),
    "necrosis": SNOMEDTerm(
        sct_id="6574001",
        fsn="Necrosis (morphologic abnormality)",
        preferred_term="Necrosis",
        korean_name="괴사",
        semantic_tag="morphologic abnormality",
    ),
    "dural_tail": SNOMEDTerm(
        sct_id="416940007",
        fsn="Dural tail sign (finding)",
        preferred_term="Dural tail sign",
        korean_name="경막 꼬리 징후",
        semantic_tag="finding",
    ),
}

# ── 증상 (finding) ───────────────────────────────────────────────────────────
SNOMED_SYMPTOMS: dict[str, SNOMEDTerm] = {
    "headache": SNOMEDTerm(
        sct_id="25064002",
        fsn="Headache (finding)",
        preferred_term="Headache",
        korean_name="두통",
        semantic_tag="finding",
    ),
    "seizure": SNOMEDTerm(
        sct_id="91175000",
        fsn="Seizure (finding)",
        preferred_term="Seizure",
        korean_name="발작",
        semantic_tag="finding",
    ),
    "focal_deficit": SNOMEDTerm(
        sct_id="57676002",
        fsn="Focal neurological deficit (finding)",
        preferred_term="Focal neurological deficit",
        korean_name="국소 신경학적 결손",
        semantic_tag="finding",
    ),
    "cognitive_decline": SNOMEDTerm(
        sct_id="386806002",
        fsn="Cognitive function finding (finding)",
        preferred_term="Cognitive dysfunction",
        korean_name="인지기능 저하",
        semantic_tag="finding",
    ),
}

# ── 처치/시술 (procedure) ────────────────────────────────────────────────────
SNOMED_PROCEDURES: dict[str, SNOMEDTerm] = {
    "craniotomy": SNOMEDTerm(
        sct_id="25353009",
        fsn="Craniotomy (procedure)",
        preferred_term="Craniotomy",
        korean_name="개두술",
        semantic_tag="procedure",
    ),
    "biopsy": SNOMEDTerm(
        sct_id="86273004",
        fsn="Biopsy (procedure)",
        preferred_term="Biopsy",
        korean_name="조직 생검",
        semantic_tag="procedure",
    ),
    "MRI_brain": SNOMEDTerm(
        sct_id="698804006",
        fsn="Magnetic resonance imaging of brain (procedure)",
        preferred_term="MRI of brain",
        korean_name="뇌 MRI",
        semantic_tag="procedure",
    ),
}


def get_tumor_sct(tumor_type: str) -> SNOMEDTerm | None:
    """'GLI', 'MEN', 'MET' → SNOMEDTerm"""
    return SNOMED_TUMORS.get(tumor_type.upper())


def get_mri_findings_for_type(tumor_type: str) -> list[SNOMEDTerm]:
    """종양 유형별 전형적 MRI 소견 SCT 목록"""
    finding_map = {
        "GLI": ["ring_enhancing", "necrosis", "brain_edema", "mass_effect"],
        "MEN": ["gadolinium_enhancement", "dural_tail", "mass_effect"],
        "MET": ["ring_enhancing", "brain_edema", "gadolinium_enhancement"],
    }
    keys = finding_map.get(tumor_type.upper(), [])
    return [SNOMED_CLINICAL_TERMS[k] for k in keys if k in SNOMED_CLINICAL_TERMS]


def format_snomed_annotation(tumor_type: str) -> str:
    """진단 보고서 주석용 SNOMED 블록"""
    term = get_tumor_sct(tumor_type)
    if not term:
        return ""
    findings = get_mri_findings_for_type(tumor_type)
    lines = [
        f"SNOMED CT [{term.sct_id}] {term.preferred_term} ({term.korean_name})",
        "전형적 MRI 소견:",
    ]
    for f in findings:
        lines.append(f"  - [{f.sct_id}] {f.preferred_term} ({f.korean_name})")
    return "\n".join(lines)
