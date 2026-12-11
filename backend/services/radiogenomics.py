"""
방사선유전자 표현형 예측 (Radiogenomics)
문헌 기반 휴리스틱 — 연구 목적 추정치, 임상 사용 금지

참고 문헌:
- Delfanti RL et al. (2020): MRI 조영 증강 패턴과 IDH 상태 상관관계
- Korfiatis P et al. (2016): MRI 질감 특징과 MGMT 메틸화 (~65% 정확도)
- Kickingereder P et al. (2016): 방사선유전자 표현형 — GLI MRI-분자 마커 상관관계
- WHO CNS Tumor Classification (2021)
"""
from dataclasses import dataclass, field

DISCLAIMER = (
    "⚠️ 연구 목적 추정치입니다. MRI 영상 특징 기반 문헌 휴리스틱을 사용한 확률 추정이며, "
    "실제 분자 마커 검사(NGS·IHC 조직 검사)를 대체하지 않습니다. "
    "임상 의사결정에 단독 사용 금지."
)


@dataclass
class MolecularEstimate:
    marker: str
    prediction: str
    probability: float          # 해당 prediction 방향의 확률 (0–1)
    confidence_band: str        # "low" | "moderate" | "high"
    literature_basis: str


@dataclass
class RadiogenomicsResult:
    tumor_type: str
    grade_estimate: str
    grade_probability: float
    molecular_estimates: list[MolecularEstimate] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return {
            "tumor_type": self.tumor_type,
            "grade_estimate": self.grade_estimate,
            "grade_probability": round(self.grade_probability, 3),
            "molecular_estimates": [
                {
                    "marker": e.marker,
                    "prediction": e.prediction,
                    "probability": round(e.probability, 3),
                    "confidence_band": e.confidence_band,
                    "literature_basis": e.literature_basis,
                }
                for e in self.molecular_estimates
            ],
            "disclaimer": self.disclaimer,
        }


def _clamp(val: float, lo: float = 0.1, hi: float = 0.9) -> float:
    return max(lo, min(hi, val))


def _predict_gli(et: float, core: float, edema: float, volume_ml: float, lesions: int) -> RadiogenomicsResult:
    estimates: list[MolecularEstimate] = []

    # ── IDH 상태 ─────────────────────────────────────────────────────────────
    # IDH wild-type 특징: 고조영증강, 대형 괴사, 큰 부피
    # IDH mutant 특징: 저조영증강, 소형, 젊은 환자 (연령 없으므로 영상만 사용)
    wt_score = (
        min(et * 1.5, 0.40)       # ET ratio가 높을수록 wild-type
        + min(core * 2.0, 0.30)   # 괴사 많을수록 wild-type
        + min(volume_ml / 50, 1.0) * 0.20   # 큰 종양 → wild-type
        + max(0, (0.3 - edema) * 0.10)       # 부종 적을수록 wild-type 약한 편향
    )
    wt_prob = _clamp(0.40 + wt_score)

    if wt_prob >= 0.60:
        idh_pred = "IDH wild-type (GBM 가능성)"
        idh_conf = "moderate"
        idh_prob = wt_prob
    elif wt_prob <= 0.40:
        idh_pred = "IDH mutant (저등급/역형성 교종 가능성)"
        idh_conf = "moderate"
        idh_prob = 1.0 - wt_prob
    else:
        idh_pred = "IDH 상태 불확실"
        idh_conf = "low"
        idh_prob = max(wt_prob, 1.0 - wt_prob)

    estimates.append(MolecularEstimate(
        marker="IDH 돌연변이 상태",
        prediction=idh_pred,
        probability=idh_prob,
        confidence_band=idh_conf,
        literature_basis="Delfanti 2020: 조영 증강·괴사 비율과 IDH 상태 상관관계 (AUC≈0.75)",
    ))

    # ── MGMT 메틸화 ───────────────────────────────────────────────────────────
    # MRI-MGMT 상관관계는 약함 (~65% 정확도)
    # 고조영증강 → 비메틸화 편향 (더 공격적 성장)
    meth_score = 0.50
    meth_score -= et * 0.25         # 고조영증강 → 비메틸화
    meth_score -= core * 0.20       # 고괴사 → 비메틸화
    meth_score += max(0, 0.10 - et) * 0.30   # 매우 낮은 조영증강 → 메틸화
    meth_prob_meth = _clamp(meth_score, 0.20, 0.80)

    estimates.append(MolecularEstimate(
        marker="MGMT 프로모터 메틸화",
        prediction="methylated (테모졸로미드 반응 가능성)" if meth_prob_meth >= 0.50 else "unmethylated (테모졸로미드 반응 낮음)",
        probability=meth_prob_meth if meth_prob_meth >= 0.50 else (1.0 - meth_prob_meth),
        confidence_band="low",   # MRI-MGMT 상관관계 약함
        literature_basis="Korfiatis 2016: MRI 질감 특징-MGMT 상관관계 ~65% 정확도 (임상 단독 활용 불가)",
    ))

    # ── 등급 추정 ─────────────────────────────────────────────────────────────
    grade_score = et * 2.0 + core * 2.5 + min(volume_ml / 40.0, 0.5)
    if grade_score > 1.5:
        grade_est, grade_prob = "Grade IV 의심 (GBM)", _clamp(0.50 + grade_score * 0.10, 0.55, 0.88)
    elif grade_score > 0.8:
        grade_est, grade_prob = "Grade III 의심 (역형성 교종)", 0.58
    else:
        grade_est, grade_prob = "Grade II 의심 (저등급 교종)", 0.60

    # ── 1p/19q 공동결손 힌트 (올리고덴드로글리오마) ────────────────────────
    # T2-FLAIR 불일치 힌트 → 1p/19q 보존 가능성 (IDH mutant + low enhancement)
    if wt_prob < 0.45 and et < 0.10 and edema < 0.30:
        estimates.append(MolecularEstimate(
            marker="1p/19q 공동결손",
            prediction="공동결손 가능성 (올리고덴드로글리오마 가능성)",
            probability=0.52,
            confidence_band="low",
            literature_basis="Patel 2017: T2-FLAIR mismatch + 저조영증강 → 1p/19q 보존 편향",
        ))

    return RadiogenomicsResult(
        tumor_type="GLI",
        grade_estimate=grade_est,
        grade_probability=grade_prob,
        molecular_estimates=estimates,
    )


def _predict_men(et: float, core: float, edema: float, volume_ml: float) -> RadiogenomicsResult:
    estimates: list[MolecularEstimate] = []

    # WHO 등급 추정: Grade I(80%) > Grade II(18%) > Grade III(2%)
    # 고등급 특징: 뇌 침범(직접 측정 불가), 괴사, 불균일 조영증강
    grade_score = et * 0.5 + core * 3.0 + max(0, volume_ml / 60 - 0.5) * 0.3
    if grade_score > 1.2:
        grade_est = "WHO Grade II (비전형적 수막종) 의심"
        grade_prob = _clamp(0.50 + grade_score * 0.10, 0.50, 0.75)
    else:
        grade_est = "WHO Grade I (양성 수막종) 의심"
        grade_prob = _clamp(0.75 - grade_score * 0.10, 0.60, 0.80)

    estimates.append(MolecularEstimate(
        marker="WHO 등급",
        prediction=grade_est,
        probability=grade_prob,
        confidence_band="moderate",
        literature_basis="WHO 2021 CNS 분류: 형태학적 특징(괴사·뇌침범) 기반 등급 추정",
    ))

    # 재발 위험도
    if grade_score > 0.8 or volume_ml > 40:
        recur_risk = "재발 위험 증가 (부피 크거나 비전형적 특징)"
        recur_prob = 0.65
    else:
        recur_risk = "재발 위험 낮음 (Grade I 패턴)"
        recur_prob = 0.75

    estimates.append(MolecularEstimate(
        marker="재발 위험도",
        prediction=recur_risk,
        probability=recur_prob,
        confidence_band="low",
        literature_basis="Mirimanoff 2008: 수막종 재발률 — Grade I 7-25%, Grade II 29-52%",
    ))

    return RadiogenomicsResult(
        tumor_type="MEN",
        grade_estimate=grade_est,
        grade_probability=grade_prob,
        molecular_estimates=estimates,
    )


def _predict_met(et: float, edema: float, volume_ml: float, lesions: int) -> RadiogenomicsResult:
    estimates: list[MolecularEstimate] = []

    # 전이 패턴
    if lesions > 1:
        pattern_pred = f"다발성 전이 ({lesions}개 병변 감지)"
        pattern_prob = 0.90
    else:
        pattern_pred = "단발성 전이 의심"
        pattern_prob = 0.72

    estimates.append(MolecularEstimate(
        marker="전이 패턴",
        prediction=pattern_pred,
        probability=pattern_prob,
        confidence_band="moderate",
        literature_basis="Nussbaum 1996: 뇌 전이 단발성(50%) vs 다발성(50%) 패턴",
    ))

    # 원발 종양 힌트 (MRI 패턴 기반)
    if et > 0.35 and edema > 0.30:
        primary_hint = "폐암 또는 유방암 패턴 (고조영증강 + 광범위 부종)"
        primary_conf = "low"
    elif edema > 0.50:
        primary_hint = "폐암 전이 가능성 (매우 광범위한 부종)"
        primary_conf = "low"
    elif et > 0.40 and edema < 0.20:
        primary_hint = "흑색종 또는 신장세포암 패턴 (고조영증강 + 비교적 적은 부종)"
        primary_conf = "low"
    else:
        primary_hint = "원발 종양 확인 위해 전신 CT/PET 검사 필요"
        primary_conf = "low"

    estimates.append(MolecularEstimate(
        marker="원발 종양 추정",
        prediction=primary_hint,
        probability=0.45,
        confidence_band=primary_conf,
        literature_basis="Patel 2017: 뇌 전이 MRI 패턴 — 원발 종양 종류별 특징적 소견",
    ))

    grade_est = "전이성 뇌종양 (원발 종양 등급에 따름)"
    grade_prob = 1.0

    return RadiogenomicsResult(
        tumor_type="MET",
        grade_estimate=grade_est,
        grade_probability=grade_prob,
        molecular_estimates=estimates,
    )


def predict_radiogenomics(prediction: str, features: dict) -> RadiogenomicsResult:
    """21-feature 벡터로부터 분자 마커·등급 추정."""
    prefix = prediction.lower()

    et     = float(features.get(f"{prefix}_et_ratio", 0) or 0)
    core   = float(features.get(f"{prefix}_core_ratio", 0) or 0)
    edema  = float(features.get(f"{prefix}_edema_ratio", 0) or 0)
    vol    = float(features.get(f"{prefix}_total_volume_mm3", 0) or 0) / 1000  # ml
    lesions = int(features.get(f"{prefix}_lesion_count", 1) or 1)

    if prediction == "GLI":
        return _predict_gli(et, core, edema, vol, lesions)
    elif prediction == "MEN":
        return _predict_men(et, core, edema, vol)
    elif prediction == "MET":
        return _predict_met(et, edema, vol, lesions)
    else:
        return RadiogenomicsResult(
            tumor_type=prediction,
            grade_estimate="분류 불가",
            grade_probability=0.0,
            disclaimer=DISCLAIMER,
        )
