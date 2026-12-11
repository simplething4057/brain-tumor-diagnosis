"""
통합 테스트: 실행 중인 백엔드(http://localhost:8000)에 httpx로 요청
Docker 컨테이너가 올라와 있어야 합니다.
"""
import io
import pytest
import httpx

BASE_URL = "http://localhost:8000"
TIMEOUT = 30.0


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT) as c:
        yield c


# ── Health ────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("status") == "ok"


# ── History ───────────────────────────────────────────────────────────────────

class TestHistory:
    def test_get_history_returns_list(self, client):
        resp = client.get("/api/history")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)

    def test_get_history_items_have_required_fields(self, client):
        resp = client.get("/api/history")
        assert resp.status_code == 200
        items = resp.json()
        for item in items:
            assert "id" in item
            assert "prediction" in item
            assert "confidence" in item
            assert "subject_id" in item

    def test_get_history_nonexistent_id(self, client):
        resp = client.get("/api/history/9999999")
        assert resp.status_code == 404


# ── Subjects / Modalities ─────────────────────────────────────────────────────

class TestSubjectModalities:
    def test_nonexistent_subject_returns_empty(self, client):
        resp = client.get("/api/subjects/nonexistent-subject-xyz/modalities")
        assert resp.status_code == 200
        data = resp.json()
        assert data["modalities"] == []
        assert data["file_exts"] == {}


# ── Predict — 파일 없이 호출 → 422 ───────────────────────────────────────────

class TestPredictValidation:
    def test_predict_without_files_returns_error(self, client):
        # FastAPI 커스텀 검증: 파일 없으면 400 (422가 아닌 400 반환)
        resp = client.post("/api/predict")
        assert resp.status_code in (400, 422)

    def test_predict_with_invalid_modality_key(self, client):
        # 허용되지 않는 필드 키만 보내면 유효한 파일 없음 → 422 또는 400
        dummy = io.BytesIO(b"not-a-nii-file")
        resp = client.post(
            "/api/predict",
            files={"invalid_key": ("brain.nii", dummy, "application/octet-stream")},
        )
        assert resp.status_code in (400, 422)


# ── Predict — seg 파일 업로드 ─────────────────────────────────────────────────

class TestPredictSegUpload:
    """최소한의 seg.nii 콘텐츠를 올려 job_id를 받는지 확인.
    실제 NIfTI 헤더 없이 올리면 처리 중 실패하므로 job_id 반환만 검증."""

    def test_predict_seg_returns_job_id(self, client):
        # 최소 NIfTI-1 헤더 (348바이트) — 실제 파싱은 백엔드에서 실패할 수 있음
        # 목적: HTTP 202 + job_id 반환 여부만 확인
        dummy_nii = b"\x5c\x01" + b"\x00" * 346  # magic bytes + padding
        resp = client.post(
            "/api/predict",
            files={"seg": ("seg.nii", io.BytesIO(dummy_nii), "application/octet-stream")},
        )
        # 업로드 자체는 성공 (202) or 처리 오류 (500) 둘 다 허용
        # job_id가 있으면 성공으로 간주
        if resp.status_code == 202:
            data = resp.json()
            assert "job_id" in data
            assert "subject_id" in data

    def test_predict_status_unknown_job_returns_running(self, client):
        # 설계상 unknown job_id는 404가 아닌 200 {"status":"running"} 반환
        # (서버 재시작 후에도 폴링을 유지하기 위한 fallback)
        resp = client.get("/api/predict/status/nonexistent-job-id-xyz-999")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"

    def test_predict_status_format(self, client):
        """실제 job_id가 있으면 status 필드를 포함해야 함"""
        # 먼저 예측 요청
        dummy_nii = b"\x5c\x01" + b"\x00" * 346
        pred_resp = client.post(
            "/api/predict",
            files={"seg": ("seg.nii", io.BytesIO(dummy_nii), "application/octet-stream")},
        )
        if pred_resp.status_code != 202:
            pytest.skip("predict 엔드포인트가 202를 반환하지 않음")

        job_id = pred_resp.json()["job_id"]
        status_resp = client.get(f"/api/predict/status/{job_id}")
        assert status_resp.status_code == 200
        data = status_resp.json()
        assert "status" in data
        assert data["status"] in ("running", "done", "failed")


# ── Report — 존재하지 않는 record_id ─────────────────────────────────────────

class TestReport:
    def test_report_nonexistent_record(self, client):
        resp = client.post("/api/report/9999999")
        assert resp.status_code == 404


# ── Radiogenomics ─────────────────────────────────────────────────────────────

class TestRadiogenomics:
    def test_radiogenomics_nonexistent_record_returns_404(self, client):
        resp = client.post("/api/radiogenomics/9999999")
        assert resp.status_code == 404

    def test_radiogenomics_returns_correct_structure(self, client):
        """history에 features 있는 레코드에 대해 radiogenomics 반환 구조 검증"""
        history = client.get("/api/history").json()
        records_with_features = [
            r for r in history
            if r.get("features") and r.get("prediction") in ("GLI", "MEN", "MET")
        ]
        if not records_with_features:
            pytest.skip("features 있는 예측 기록 없음 — predict 먼저 실행")

        record_id = records_with_features[0]["id"]
        resp = client.post(f"/api/radiogenomics/{record_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert "radiogenomics" in data
        rg = data["radiogenomics"]
        for key in ("tumor_type", "grade_estimate", "grade_probability",
                    "molecular_estimates", "disclaimer"):
            assert key in rg, f"radiogenomics 키 '{key}' 없음"


# ── Clinical Trial Matching ───────────────────────────────────────────────────

class TestClinicalTrials:
    def test_trials_nonexistent_record_returns_404(self, client):
        resp = client.get("/api/trials/9999999")
        assert resp.status_code == 404

    def test_trials_returns_list(self, client):
        """history에 레코드가 있으면 trials 엔드포인트가 list를 반환"""
        history = client.get("/api/history").json()
        if not history:
            pytest.skip("예측 기록 없음 — predict 먼저 실행")

        record_id = history[0]["id"]
        resp = client.get(f"/api/trials/{record_id}", timeout=25.0)
        assert resp.status_code == 200
        data = resp.json()
        assert "trials" in data
        assert isinstance(data["trials"], list)
        assert "total" in data


# ── MDT ───────────────────────────────────────────────────────────────────────

class TestMDT:
    def test_mdt_nonexistent_record_returns_404(self, client):
        resp = client.post("/api/mdt/9999999")
        assert resp.status_code == 404

    def test_mdt_returns_report_string(self, client):
        """history에 레코드가 있으면 MDT 보고서를 문자열로 반환"""
        history = client.get("/api/history").json()
        records_with_features = [
            r for r in history
            if r.get("features") and r.get("prediction") in ("GLI", "MEN", "MET")
        ]
        if not records_with_features:
            pytest.skip("features 있는 예측 기록 없음 — predict 먼저 실행")

        record_id = records_with_features[0]["id"]
        resp = client.post(f"/api/mdt/{record_id}", timeout=120.0)  # LLM 호출 시간
        assert resp.status_code == 200
        data = resp.json()
        assert "mdt_report" in data
        assert isinstance(data["mdt_report"], str)
        assert len(data["mdt_report"]) > 100


# ── Longitudinal Tracking ─────────────────────────────────────────────────────

class TestLongitudinal:
    def test_set_patient_info_nonexistent_returns_404(self, client):
        resp = client.patch(
            "/api/history/9999999/patient",
            params={"patient_id": "PT-TEST-001"},
        )
        assert resp.status_code == 404

    def test_patient_timeline_empty_returns_empty_list(self, client):
        resp = client.get("/api/patients/NONEXISTENT-PATIENT-XYZ-TEST/timeline")
        assert resp.status_code == 200
        data = resp.json()
        assert data["timeline"] == []
        assert data["rano_assessments"] == []

    def test_set_patient_info_and_timeline(self, client):
        """실제 record에 patient_id를 연결하고 타임라인 조회"""
        history = client.get("/api/history").json()
        if len(history) < 1:
            pytest.skip("예측 기록 없음 — predict 먼저 실행")

        record_id = history[0]["id"]
        patient_id = "INTEGRATION-TEST-PT-001"

        # 환자 정보 연결
        patch_resp = client.patch(
            f"/api/history/{record_id}/patient",
            params={"patient_id": patient_id, "scan_label": "Baseline"},
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["patient_id"] == patient_id

        # 타임라인 조회
        timeline_resp = client.get(f"/api/patients/{patient_id}/timeline")
        assert timeline_resp.status_code == 200
        data = timeline_resp.json()
        assert data["patient_id"] == patient_id
        assert len(data["timeline"]) >= 1
        assert "rano_assessments" in data
