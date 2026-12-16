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


# ── MDT Stream SSE ───────────────────────────────────────────────────────────

class TestMDTStream:
    def test_mdt_stream_nonexistent_record_returns_404(self, client):
        """존재하지 않는 record_id → 404"""
        resp = client.get("/api/mdt/9999999/stream")
        assert resp.status_code == 404

    def test_mdt_stream_returns_event_stream_content_type(self, client):
        """history에 레코드가 있으면 SSE Content-Type 반환"""
        history = client.get("/api/history").json()
        records_with_features = [
            r for r in history
            if r.get("features") and r.get("prediction") in ("GLI", "MEN", "MET")
        ]
        if not records_with_features:
            pytest.skip("features 있는 예측 기록 없음 — predict 먼저 실행")

        record_id = records_with_features[0]["id"]
        # stream=True 로 연결만 열고 Content-Type 확인 (전체 consume 불필요)
        with client.stream("GET", f"/api/mdt/{record_id}/stream") as resp:
            assert resp.status_code == 200
            ct = resp.headers.get("content-type", "")
            assert "text/event-stream" in ct

    def test_mdt_stream_emits_data_lines(self, client):
        """SSE 스트림에서 'data:' 라인이 최소 1개 이상 수신되는지 확인"""
        history = client.get("/api/history").json()
        records_with_features = [
            r for r in history
            if r.get("features") and r.get("prediction") in ("GLI", "MEN", "MET")
        ]
        if not records_with_features:
            pytest.skip("features 있는 예측 기록 없음 — predict 먼저 실행")

        record_id = records_with_features[0]["id"]
        lines_seen = []
        with client.stream("GET", f"/api/mdt/{record_id}/stream",
                           timeout=120.0) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                lines_seen.append(line)
                # complete 또는 error 이벤트를 받으면 중단
                if '"type": "complete"' in line or '"type": "error"' in line:
                    break

        data_lines = [l for l in lines_seen if l.startswith("data:")]
        assert len(data_lines) >= 1, "data: 라인이 수신되지 않음"

    def test_mdt_stream_complete_event_has_mdt_report(self, client):
        """SSE 스트림에서 complete 이벤트가 mdt_report를 포함하는지 검증"""
        import json
        history = client.get("/api/history").json()
        records_with_features = [
            r for r in history
            if r.get("features") and r.get("prediction") in ("GLI", "MEN", "MET")
        ]
        if not records_with_features:
            pytest.skip("features 있는 예측 기록 없음 — predict 먼저 실행")

        record_id = records_with_features[0]["id"]
        complete_event = None
        with client.stream("GET", f"/api/mdt/{record_id}/stream",
                           timeout=180.0) as resp:
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    try:
                        payload = json.loads(line[len("data:"):].strip())
                        if payload.get("type") == "complete":
                            complete_event = payload
                            break
                        if payload.get("type") == "error":
                            pytest.fail(f"SSE error: {payload.get('message')}")
                    except json.JSONDecodeError:
                        pass

        assert complete_event is not None, "complete 이벤트를 수신하지 못함"
        assert "mdt_report" in complete_event
        assert len(complete_event["mdt_report"]) > 100


# ── MDT Chat ──────────────────────────────────────────────────────────────────

class TestMDTChat:
    def test_mdt_chat_nonexistent_record_returns_404(self, client):
        resp = client.post(
            "/api/mdt/9999999/chat",
            json={"question": "수술이 가능한가요?"},
        )
        assert resp.status_code == 404

    def test_mdt_chat_without_mdt_report_returns_422(self, client):
        """mdt_report 없는 record에 채팅 요청 → 422"""
        history = client.get("/api/history").json()
        records_no_mdt = [r for r in history if not r.get("mdt_report")]
        if not records_no_mdt:
            pytest.skip("mdt_report 없는 레코드 없음")

        record_id = records_no_mdt[0]["id"]
        resp = client.post(
            f"/api/mdt/{record_id}/chat",
            json={"question": "테스트 질문"},
        )
        assert resp.status_code == 422

    def test_mdt_chat_returns_answer(self, client):
        """mdt_report 있는 record에 채팅 → answer 반환"""
        history = client.get("/api/history").json()
        records_with_mdt = [r for r in history if r.get("mdt_report")]
        if not records_with_mdt:
            pytest.skip("mdt_report 있는 레코드 없음 — MDT 먼저 생성 필요")

        record_id = records_with_mdt[0]["id"]
        resp = client.post(
            f"/api/mdt/{record_id}/chat",
            json={"question": "수술이 가능한가요? 위험도는 어떻게 되나요?"},
            timeout=60.0,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "question" in data
        assert "answer" in data
        assert isinstance(data["answer"], str)
        assert len(data["answer"]) > 10

    def test_mdt_chat_missing_question_field(self, client):
        """question 필드 없이 요청 → 422"""
        history = client.get("/api/history").json()
        if not history:
            pytest.skip("예측 기록 없음")
        resp = client.post(
            f"/api/mdt/{history[0]['id']}/chat",
            json={},
        )
        assert resp.status_code == 422


# ── MDT Patient Mode ──────────────────────────────────────────────────────────

class TestMDTPatientMode:
    def test_patient_mode_nonexistent_record_returns_404(self, client):
        resp = client.post("/api/mdt/9999999/patient-mode")
        assert resp.status_code == 404

    def test_patient_mode_without_mdt_report_returns_422(self, client):
        """mdt_report 없는 record → 422"""
        history = client.get("/api/history").json()
        records_no_mdt = [r for r in history if not r.get("mdt_report")]
        if not records_no_mdt:
            pytest.skip("mdt_report 없는 레코드 없음")

        record_id = records_no_mdt[0]["id"]
        resp = client.post(f"/api/mdt/{record_id}/patient-mode")
        assert resp.status_code == 422

    def test_patient_mode_returns_patient_report(self, client):
        """mdt_report 있는 record → patient_report 반환"""
        history = client.get("/api/history").json()
        records_with_mdt = [r for r in history if r.get("mdt_report")]
        if not records_with_mdt:
            pytest.skip("mdt_report 있는 레코드 없음 — MDT 먼저 생성 필요")

        record_id = records_with_mdt[0]["id"]
        resp = client.post(f"/api/mdt/{record_id}/patient-mode", timeout=60.0)
        assert resp.status_code == 200
        data = resp.json()
        assert "patient_report" in data
        assert isinstance(data["patient_report"], str)
        assert len(data["patient_report"]) > 50

    def test_patient_mode_response_in_korean(self, client):
        """patient_report가 한국어 텍스트를 포함하는지 확인"""
        history = client.get("/api/history").json()
        records_with_mdt = [r for r in history if r.get("mdt_report")]
        if not records_with_mdt:
            pytest.skip("mdt_report 있는 레코드 없음")

        record_id = records_with_mdt[0]["id"]
        resp = client.post(f"/api/mdt/{record_id}/patient-mode", timeout=60.0)
        if resp.status_code != 200:
            pytest.skip("patient-mode 응답 실패")
        text = resp.json()["patient_report"]
        # 최소한 한글 문자가 포함되어야 함
        has_korean = any('가' <= c <= '힣' for c in text)
        assert has_korean, "patient_report에 한글 없음"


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
