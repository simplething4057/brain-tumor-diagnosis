"""
ClinicalTrials.gov API v2 — 모집 중 임상시험 조회
종양 유형 및 분자 마커 기반 필터링
"""
import httpx
from loguru import logger

CT_GOV_URL = "https://clinicaltrials.gov/api/v2/studies"

CONDITION_MAP = {
    "GLI": "glioma",
    "MEN": "meningioma",
    "MET": "brain metastasis",
}

_FIELDS = ",".join([
    "NCTId",
    "BriefTitle",
    "Phase",
    "BriefSummary",
    "EligibilityCriteria",
    "OverallStatus",
    "StartDate",
    "PrimaryCompletionDate",
    "LocationFacility",
    "LocationCountry",
    "InterventionName",
    "InterventionType",
    "Condition",
])


def _build_query(prediction: str, molecular: dict | None) -> str:
    base = CONDITION_MAP.get(prediction, prediction)
    extras: list[str] = []

    if prediction == "GLI" and molecular:
        idh = molecular.get("idh_status", "")
        if idh == "wild-type":
            extras.append("glioblastoma IDH wild-type")
        elif idh == "mutant":
            extras.append("IDH mutant glioma low-grade")
        mgmt = molecular.get("mgmt_status", "")
        if mgmt == "methylated":
            extras.append("MGMT methylated temozolomide")

    return base + (" " + " ".join(extras) if extras else "")


async def fetch_trials(
    prediction: str,
    molecular_markers: dict | None = None,
    max_results: int = 5,
    timeout: float = 12.0,
) -> list[dict]:
    """종양 유형 → ClinicalTrials.gov API v2 조회, 최대 max_results 반환."""
    query = _build_query(prediction, molecular_markers)
    params = {
        "query.cond": query,
        "filter.overallStatus": "RECRUITING",
        "pageSize": max_results,
        "sort": "@relevance",
        "fields": _FIELDS,
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(CT_GOV_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException:
        logger.warning(f"ClinicalTrials.gov 타임아웃: {query}")
        return []
    except httpx.HTTPStatusError as e:
        logger.error(f"ClinicalTrials.gov 오류 {e.response.status_code}: {e.response.text[:200]}")
        return []
    except Exception as e:
        logger.error(f"ClinicalTrials.gov 호출 실패: {e}")
        return []

    results = []
    for study in data.get("studies", []):
        proto = study.get("protocolSection", {})
        id_mod   = proto.get("identificationModule", {})
        stat_mod = proto.get("statusModule", {})
        desc_mod = proto.get("descriptionModule", {})
        design   = proto.get("designModule", {})
        elig     = proto.get("eligibilityModule", {})
        contacts = proto.get("contactsLocationsModule", {})

        nct_id = id_mod.get("nctId", "")
        phases = design.get("phases", [])

        # 국가 필터 (한국 우선, 없으면 모두 반환)
        locations = contacts.get("locations", [])
        countries = {loc.get("country", "") for loc in locations}
        korea_first = "Korea, Republic of" in countries or "South Korea" in countries

        # 개입 종류 (약물, 방사선 등)
        interventions = proto.get("armsInterventionsModule", {}).get("interventions", [])
        intervention_summary = "; ".join(
            f"{i.get('type','')}: {i.get('name','')}"
            for i in interventions[:3]
        )

        results.append({
            "nct_id": nct_id,
            "title": id_mod.get("briefTitle", ""),
            "phase": ", ".join(phases) if phases else "N/A",
            "status": stat_mod.get("overallStatus", ""),
            "summary": (desc_mod.get("briefSummary", "") or "")[:350],
            "eligibility_snippet": (elig.get("eligibilityCriteria", "") or "")[:400],
            "interventions": intervention_summary,
            "korea_site": korea_first,
            "url": f"https://clinicaltrials.gov/study/{nct_id}",
        })

    # 한국 사이트 보유 임상시험 우선 정렬
    results.sort(key=lambda r: (not r["korea_site"], r["nct_id"]))
    return results
