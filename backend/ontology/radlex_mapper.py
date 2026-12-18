"""
RadLex (Radiology Lexicon) 매핑
--------------------------------
출처: https://radlex.org  — RSNA 발행, 비상업적 사용 무료
버전: RadLex 4.1

21개 RF 특징 → RadLex RID 코드
MRI 시퀀스, 종양 구역, 영상 패턴 → RID 코드
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RadLexTerm:
    rid: str          # e.g. "RID49764"
    label_en: str
    label_ko: str
    definition: str = ""


# ── MRI 시퀀스 ───────────────────────────────────────────────────────────────
RADLEX_MRI_SEQUENCES: dict[str, RadLexTerm] = {
    "T1c": RadLexTerm(
        rid="RID11099",
        label_en="T1-weighted contrast-enhanced MRI",
        label_ko="T1 조영증강 MRI (T1c)",
        definition="Gadolinium 조영제 투여 후 T1 강조 영상; BBB 파괴 부위에서 조영증강",
    ),
    "T1n": RadLexTerm(
        rid="RID11094",
        label_en="T1-weighted MRI",
        label_ko="T1 강조 MRI",
    ),
    "T2": RadLexTerm(
        rid="RID11097",
        label_en="T2-weighted MRI",
        label_ko="T2 강조 MRI",
    ),
    "FLAIR": RadLexTerm(
        rid="RID11060",
        label_en="Fluid-attenuated inversion recovery MRI",
        label_ko="FLAIR MRI (액체 감쇄 역전 회복)",
        definition="CSF 신호를 억제해 뇌실 주변 병변 및 부종 강조",
    ),
}

# ── BraTS 종양 구역 (Tumor Sub-regions) ─────────────────────────────────────
RADLEX_TUMOR_REGIONS: dict[str, RadLexTerm] = {
    "ET": RadLexTerm(
        rid="RID49764",
        label_en="Enhancing Tumor",
        label_ko="조영증강 종양 (ET)",
        definition="Gadolinium 조영제에 의해 T1c에서 밝게 보이는 활성 종양 조직",
    ),
    "NCR": RadLexTerm(
        rid="RID49763",
        label_en="Necrotic Core",
        label_ko="괴사 중심부 (NCR)",
        definition="중심부 허혈성 괴사; T1c에서 조영증강 없음",
    ),
    "ED": RadLexTerm(
        rid="RID49762",
        label_en="Peritumoral Edema",
        label_ko="종양 주위 부종 (ED/FLAIR)",
        definition="종양 침윤 또는 혈관성 부종; T2/FLAIR에서 고신호강도",
    ),
}

# ── 21개 RF 특징 → RadLex 매핑 ──────────────────────────────────────────────
# feature key 형식: {tumor_type_lower}_{feature_name}
# e.g. "gli_et_ratio", "men_total_volume_mm3"
RADLEX_FEATURES: dict[str, RadLexTerm] = {
    # ET ratio (조영증강 분율)
    "et_ratio": RadLexTerm(
        rid="RID49764",
        label_en="Enhancing Tumor Volume Ratio",
        label_ko="조영증강 종양 부피 분율",
        definition="전체 종양 부피 대비 ET 부피 비율; 고등급 교종에서 높음",
    ),
    # Edema ratio (부종 분율)
    "edema_ratio": RadLexTerm(
        rid="RID49762",
        label_en="Peritumoral Edema Ratio",
        label_ko="종양 주위 부종 분율",
        definition="전체 병변 부피 대비 ED 부피 비율; 전이성·침윤성 종양에서 높음",
    ),
    # Necrotic core ratio (괴사 분율)
    "core_ratio": RadLexTerm(
        rid="RID49763",
        label_en="Necrotic Core Ratio",
        label_ko="괴사 중심부 분율",
        definition="전체 종양 부피 대비 NCR 부피 비율; GBM에서 20% 초과 흔함",
    ),
    # Total volume
    "total_volume_mm3": RadLexTerm(
        rid="RID39759",
        label_en="Tumor Volume",
        label_ko="종양 부피 (mm³)",
        definition="세그멘테이션 마스크 기반 종양 총 부피",
    ),
    # Total voxels
    "total_voxels": RadLexTerm(
        rid="RID39759",
        label_en="Tumor Voxel Count",
        label_ko="종양 복셀 수",
    ),
    # Lesion count
    "lesion_count": RadLexTerm(
        rid="RID50033",
        label_en="Number of Lesions",
        label_ko="병변 개수",
        definition="독립적으로 분리된 종양 병변의 수; 다발성이면 전이 가능성 증가",
    ),
    # Has tumor flag
    "has_tumor": RadLexTerm(
        rid="RID39759",
        label_en="Tumor Present",
        label_ko="종양 존재 여부",
    ),
}

# ── 영상 패턴 ────────────────────────────────────────────────────────────────
RADLEX_IMAGING_PATTERNS: dict[str, RadLexTerm] = {
    "ring_enhancement": RadLexTerm(
        rid="RID13173",
        label_en="Ring-enhancing lesion",
        label_ko="Ring enhancement 패턴",
        definition="중심 괴사 주위를 조영증강 조직이 고리 모양으로 둘러싼 패턴; GBM·전이암에서 흔함",
    ),
    "dural_tail": RadLexTerm(
        rid="RID13173",
        label_en="Dural tail sign",
        label_ko="경막 꼬리 징후 (Dural tail sign)",
        definition="경막 부착 종양에서 경막을 따라 조영증강이 뻗어나가는 소견; 뇌수막종에서 전형적",
    ),
    "bbb_disruption": RadLexTerm(
        rid="RID39799",
        label_en="Blood-brain barrier disruption",
        label_ko="혈뇌장벽(BBB) 파괴",
        definition="종양 신생혈관 형성으로 BBB 파괴 → T1c에서 Gadolinium 누출",
    ),
    "brain_edema": RadLexTerm(
        rid="RID50016",
        label_en="Vasogenic brain edema",
        label_ko="혈관성 뇌부종",
        definition="종양 주위 혈관 투과성 증가로 발생; T2/FLAIR 고신호강도",
    ),
}


def get_feature_rid(feature_name: str) -> RadLexTerm | None:
    """'gli_et_ratio' → 'et_ratio' 키로 조회"""
    # tumor prefix 제거: gli_et_ratio → et_ratio
    for prefix in ("gli_", "men_", "met_"):
        if feature_name.startswith(prefix):
            feature_name = feature_name[len(prefix):]
            break
    return RADLEX_FEATURES.get(feature_name)


def annotate_features(features: dict) -> dict:
    """
    predict.py 반환 features dict에 RadLex 주석 추가

    Returns:
        {
            "gli_et_ratio": {
                "value": 0.42,
                "radlex": {"rid": "RID49764", "label_en": "...", "label_ko": "..."}
            },
            ...
        }
    """
    annotated = {}
    for key, value in features.items():
        term = get_feature_rid(key)
        entry = {"value": value}
        if term:
            entry["radlex"] = {
                "rid": term.rid,
                "label_en": term.label_en,
                "label_ko": term.label_ko,
            }
        annotated[key] = entry
    return annotated
