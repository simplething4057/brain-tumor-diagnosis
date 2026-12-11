"""
단위 테스트: services/trial_matching.py
- fetch_trials 함수 (httpx 모의)
- 쿼리 빌드 로직 / 결과 파싱 / 오류 처리
"""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── 헬퍼: ClinicalTrials API 응답 샘플 ────────────────────────────────────────

def _make_ct_response(nct_id="NCT12345678", with_korea=False):
    """최소 ClinicalTrials API v2 응답 구조"""
    site = {
        "facility": {
            "name": "서울아산병원" if with_korea else "Mayo Clinic",
        },
        "country": "Korea, Republic of" if with_korea else "United States",
    }
    return {
        "studies": [
            {
                "protocolSection": {
                    "identificationModule": {
                        "nctId": nct_id,
                        "briefTitle": "Test Brain Tumor Trial",
                    },
                    "statusModule": {
                        "overallStatus": "RECRUITING",
                        "phase": "PHASE2",
                    },
                    "descriptionModule": {
                        "briefSummary": "A test study about brain tumors. " * 10,
                    },
                    "eligibilityModule": {
                        "eligibilityCriteria": "Inclusion: Histologically confirmed glioma. " * 5,
                    },
                    "armsInterventionsModule": {
                        "interventions": [
                            {"interventionType": "Drug", "interventionName": "Temozolomide"},
                        ]
                    },
                    "contactsLocationsModule": {
                        "locations": [site],
                    },
                }
            }
        ]
    }


def _run_async(coro):
    """pytest-asyncio 없이 비동기 테스트 실행"""
    return asyncio.run(coro)


class TestFetchTrials:
    def test_returns_list_on_success(self):
        from services.trial_matching import fetch_trials

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _make_ct_response()
        mock_response.raise_for_status = MagicMock()

        with patch("services.trial_matching.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            result = _run_async(fetch_trials("GLI"))

        assert isinstance(result, list)
        assert len(result) == 1

    def test_trial_dict_contains_required_keys(self):
        from services.trial_matching import fetch_trials

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = _make_ct_response()
        mock_response.raise_for_status = MagicMock()

        with patch("services.trial_matching.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            result = _run_async(fetch_trials("GLI"))

        assert len(result) == 1
        trial = result[0]
        for key in ("nct_id", "title", "status", "url"):
            assert key in trial, f"키 '{key}' 없음"

    def test_korea_site_sorted_first(self):
        from services.trial_matching import fetch_trials

        resp = _make_ct_response(with_korea=True)
        resp["studies"].append({
            "protocolSection": {
                "identificationModule": {"nctId": "NCT99999999", "briefTitle": "US Only Trial"},
                "statusModule": {"overallStatus": "RECRUITING", "phase": "PHASE1"},
                "descriptionModule": {"briefSummary": "US study"},
                "eligibilityModule": {"eligibilityCriteria": "Adults only"},
                "armsInterventionsModule": {"interventions": []},
                "contactsLocationsModule": {"locations": [
                    {"facility": {"name": "Mayo"}, "country": "United States"}
                ]},
            }
        })

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = resp
        mock_response.raise_for_status = MagicMock()

        with patch("services.trial_matching.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            result = _run_async(fetch_trials("GLI"))

        assert result[0]["korea_site"] is True

    def test_timeout_returns_empty_list(self):
        from services.trial_matching import fetch_trials
        import httpx

        with patch("services.trial_matching.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("timeout"))
            mock_client_cls.return_value = mock_client

            result = _run_async(fetch_trials("GLI"))

        assert result == []

    def test_http_error_returns_empty_list(self):
        from services.trial_matching import fetch_trials
        import httpx

        with patch("services.trial_matching.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_response = MagicMock()
            mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                "500", request=MagicMock(), response=MagicMock()
            )
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            result = _run_async(fetch_trials("MEN"))

        assert result == []

    def test_empty_studies_returns_empty_list(self):
        from services.trial_matching import fetch_trials

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"studies": []}
        mock_response.raise_for_status = MagicMock()

        with patch("services.trial_matching.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client_cls.return_value = mock_client

            result = _run_async(fetch_trials("MET"))

        assert result == []


class TestConditionMap:
    def test_all_tumor_types_have_condition(self):
        from services.trial_matching import CONDITION_MAP
        for tumor_type in ("GLI", "MEN", "MET"):
            assert tumor_type in CONDITION_MAP
            assert len(CONDITION_MAP[tumor_type]) > 0
