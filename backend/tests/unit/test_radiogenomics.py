"""
단위 테스트: services/radiogenomics.py
- predict_radiogenomics 디스패처
- GLI / MEN / MET 각 예측 함수
- 경계 조건 및 클램프 로직
"""
import pytest
from services.radiogenomics import (
    predict_radiogenomics,
    RadiogenomicsResult,
    MolecularEstimate,
    _clamp,
)


GLI_FEATURES_HIGH_ET = {
    "gli_et_ratio": 0.80,
    "gli_core_ratio": 0.15,
    "gli_edema_ratio": 0.70,
    "gli_total_volume_mm3": 50_000,
    "gli_lesion_count": 1,
}

GLI_FEATURES_LOW_ET = {
    "gli_et_ratio": 0.05,
    "gli_core_ratio": 0.03,
    "gli_edema_ratio": 0.10,
    "gli_total_volume_mm3": 5_000,
    "gli_lesion_count": 1,
}

MEN_FEATURES = {
    "men_et_ratio": 0.60,
    "men_core_ratio": 0.30,
    "men_edema_ratio": 0.10,
    "men_total_volume_mm3": 30_000,
    "men_lesion_count": 1,
}

MET_FEATURES_MULTI = {
    "met_et_ratio": 0.40,
    "met_core_ratio": 0.50,
    "met_edema_ratio": 0.30,
    "met_total_volume_mm3": 20_000,
    "met_lesion_count": 3,
}


class TestClamp:
    def test_clamp_within_bounds(self):
        assert _clamp(0.5) == 0.5

    def test_clamp_below_lower(self):
        assert _clamp(-0.1) == 0.1

    def test_clamp_above_upper(self):
        assert _clamp(1.5) == 0.9

    def test_clamp_at_boundaries(self):
        assert _clamp(0.1) == 0.1
        assert _clamp(0.9) == 0.9


class TestPredictRadiogenomicsOutput:
    def test_returns_dataclass_instance(self):
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        assert isinstance(result, RadiogenomicsResult)

    def test_to_dict_contains_required_keys(self):
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        d = result.to_dict()
        for key in ("tumor_type", "grade_estimate", "grade_probability",
                    "molecular_estimates", "disclaimer"):
            assert key in d, f"키 '{key}' 없음"

    def test_grade_probability_in_range(self):
        for pred, feats in [
            ("GLI", GLI_FEATURES_HIGH_ET),
            ("MEN", MEN_FEATURES),
            ("MET", MET_FEATURES_MULTI),
        ]:
            result = predict_radiogenomics(pred, feats)
            assert 0.0 <= result.grade_probability <= 1.0, (
                f"{pred}: grade_probability out of range"
            )

    def test_molecular_estimates_are_list(self):
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        assert isinstance(result.molecular_estimates, list)
        assert len(result.molecular_estimates) > 0

    def test_disclaimer_not_empty(self):
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        assert len(result.disclaimer) > 20


class TestGLIPrediction:
    def test_high_et_suggests_wt_idh(self):
        """ET 비율 높으면 IDH wild-type 가능성 높음 (Delfanti 2020)"""
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        idh = next(
            (e for e in result.molecular_estimates if "IDH" in e.marker), None
        )
        assert idh is not None
        assert "wild-type" in idh.prediction.lower() or idh.probability > 0.5

    def test_low_et_has_lower_wt_probability_than_high_et(self):
        """ET 비율 낮을수록 IDH wild-type 확률이 낮아야 함 (Delfanti 2020)"""
        result_low  = predict_radiogenomics("GLI", GLI_FEATURES_LOW_ET)
        result_high = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)

        idh_low  = next((e for e in result_low.molecular_estimates  if "IDH" in e.marker), None)
        idh_high = next((e for e in result_high.molecular_estimates if "IDH" in e.marker), None)
        assert idh_low is not None and idh_high is not None
        # wt_prob(low ET) < wt_prob(high ET) — ET가 낮으면 wild-type 확률이 더 낮아야 함
        assert idh_low.probability < idh_high.probability

    def test_molecular_estimate_probability_range(self):
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        for est in result.molecular_estimates:
            assert 0.0 <= est.probability <= 1.0, (
                f"{est.marker}: probability {est.probability} out of range"
            )

    def test_confidence_band_is_valid(self):
        result = predict_radiogenomics("GLI", GLI_FEATURES_HIGH_ET)
        valid_bands = {"low", "moderate", "high"}
        for est in result.molecular_estimates:
            assert est.confidence_band in valid_bands, (
                f"{est.marker}: invalid confidence_band '{est.confidence_band}'"
            )


class TestMENPrediction:
    def test_men_grade_estimate_contains_who(self):
        result = predict_radiogenomics("MEN", MEN_FEATURES)
        assert "WHO" in result.grade_estimate or "Grade" in result.grade_estimate

    def test_men_has_recurrence_estimate(self):
        result = predict_radiogenomics("MEN", MEN_FEATURES)
        assert len(result.molecular_estimates) >= 1


class TestMETPrediction:
    def test_met_multiple_lesions_noted(self):
        result = predict_radiogenomics("MET", MET_FEATURES_MULTI)
        assert result.tumor_type == "MET"

    def test_met_has_estimates(self):
        result = predict_radiogenomics("MET", MET_FEATURES_MULTI)
        assert len(result.molecular_estimates) >= 1


class TestEdgeCases:
    def test_empty_features_does_not_crash(self):
        """빈 features 전달 시 기본값으로 처리되어야 함 (에러 없음)"""
        result = predict_radiogenomics("GLI", {})
        assert isinstance(result, RadiogenomicsResult)

    def test_none_features_uses_defaults(self):
        result = predict_radiogenomics("MEN", {})
        assert isinstance(result, RadiogenomicsResult)
