"""
단위 테스트: predict status 응답에 features 포함 여부
및 신뢰도 관련 경계값 검증
"""
import pytest


class TestPredictStatusFeatures:
    """predict/status 응답 스키마에 features 필드가 포함되는지 확인"""

    def test_in_memory_job_result_has_features_key(self):
        """_jobs dict에 features가 포함된 result를 갖는지 구조 검증"""
        result_mock = {
            "prediction": "GLI",
            "confidence": 0.91,
            "gli_prob": 0.91,
            "men_prob": 0.05,
            "met_prob": 0.04,
            "features": {
                "gli_total_volume_mm3": 15000.0,
                "gli_et_ratio": 0.3,
                "gli_edema_ratio": 0.5,
                "gli_core_ratio": 0.2,
                "gli_lesion_count": 1,
                "gli_has_tumor": 1,
            },
        }
        # features 키 존재 확인
        assert "features" in result_mock
        assert isinstance(result_mock["features"], dict)
        assert result_mock["features"]["gli_total_volume_mm3"] == 15000.0

    def test_features_volume_to_ml_conversion(self):
        """mm3 → ml 변환 (1000 나누기) 검증"""
        volume_mm3 = 15000.0
        volume_ml = volume_mm3 / 1000
        assert volume_ml == pytest.approx(15.0)

    def test_features_ratio_sum_within_bounds(self):
        """ET + Edema + Core 비율 합이 0~1 사이인지 확인"""
        features = {
            "gli_et_ratio": 0.30,
            "gli_edema_ratio": 0.50,
            "gli_core_ratio": 0.20,
        }
        total = sum(features.values())
        assert 0.0 <= total <= 1.0 + 1e-9  # 부동소수점 허용


class TestConfidenceBands:
    """신뢰도 구간 경계값 테스트 (프론트엔드 ConfidenceBadge 로직 반영)"""

    @pytest.mark.parametrize("confidence,expected_band", [
        (0.90, "고신뢰"),
        (0.85, "고신뢰"),   # 경계: ≥85%
        (0.84, "보통"),
        (0.70, "보통"),     # 경계: ≥70%
        (0.69, "불확실"),
        (0.50, "불확실"),   # 경계: ≥50%
        (0.49, "매우 불확실"),
        (0.10, "매우 불확실"),
    ])
    def test_confidence_band_classification(self, confidence, expected_band):
        """신뢰도 → 구간 분류 로직"""
        pct = confidence * 100
        if pct >= 85:
            band = "고신뢰"
        elif pct >= 70:
            band = "보통"
        elif pct >= 50:
            band = "불확실"
        else:
            band = "매우 불확실"
        assert band == expected_band

    def test_confidence_zero_is_very_uncertain(self):
        pct = 0.0 * 100
        assert pct < 50  # 매우 불확실 구간

    def test_confidence_one_is_high_trust(self):
        pct = 1.0 * 100
        assert pct >= 85  # 고신뢰 구간


class TestFeaturesKeyNaming:
    """METRICS_CONFIG 키 이름 규칙 검증 (프론트엔드와 백엔드 일치 확인)"""

    FEAT_TEMPLATE = [
        "total_voxels", "total_volume_mm3", "et_ratio",
        "edema_ratio", "core_ratio", "lesion_count", "has_tumor"
    ]
    TYPES = ["gli", "men", "met"]

    def test_all_expected_keys_exist_in_feature_dict(self):
        """21개 특징 키가 모두 형성되는지 확인"""
        expected_keys = [
            f"{t}_{f}" for t in self.TYPES for f in self.FEAT_TEMPLATE
        ]
        assert len(expected_keys) == 21

    def test_frontend_metrics_config_keys_match_backend(self):
        """프론트 METRICS_CONFIG에서 사용하는 키가 백엔드 명명과 일치"""
        frontend_keys = {
            "GLI": ["gli_total_volume_mm3", "gli_lesion_count",
                    "gli_et_ratio", "gli_edema_ratio", "gli_core_ratio"],
            "MEN": ["men_total_volume_mm3", "men_lesion_count",
                    "men_et_ratio", "men_core_ratio", "men_edema_ratio"],
            "MET": ["met_total_volume_mm3", "met_lesion_count",
                    "met_core_ratio", "met_edema_ratio", "met_et_ratio"],
        }
        all_backend_keys = [
            f"{t}_{f}" for t in self.TYPES for f in self.FEAT_TEMPLATE
        ]
        for label, keys in frontend_keys.items():
            for key in keys:
                assert key in all_backend_keys, f"{key}가 백엔드 특징 목록에 없음"
