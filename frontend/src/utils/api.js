import axios from "axios";

const api = axios.create({
  baseURL: "/api",
  timeout: 60000, // 기본 1분 (파일 업로드 / 상태 폴링용)
});

/**
 * MRI 파일 업로드 → 백그라운드 예측 시작
 * 즉시 { job_id, subject_id, status: "running", file_exts } 반환
 */
export async function predict(files) {
  const formData = new FormData();
  if (files.seg) formData.append("seg", files.seg);
  if (files.t1c) formData.append("t1c", files.t1c);
  if (files.t1n) formData.append("t1n", files.t1n);
  if (files.t2f) formData.append("t2f", files.t2f);
  if (files.t2w) formData.append("t2w", files.t2w);

  const { data } = await api.post("/predict", formData, {
    headers: { "Content-Type": "multipart/form-data" },
    timeout: 60000, // 파일 업로드: 1분
  });
  return data;
}

/**
 * 예측 상태 폴링 — 완료 또는 실패까지 반복 (타임아웃 없음)
 * @param {string} jobId
 * @param {function} onTick — 매 폴링마다 { elapsedSec } 전달
 * @param {number} intervalMs — 폴링 간격 (기본 3초)
 */
export async function pollPredictStatus(jobId, onTick, intervalMs = 3000) {
  const startTime = Date.now();

  while (true) {
    await new Promise((r) => setTimeout(r, intervalMs));

    const elapsedSec = Math.floor((Date.now() - startTime) / 1000);
    if (onTick) onTick({ elapsedSec });

    try {
      const { data } = await api.get(`/predict/status/${jobId}`, {
        timeout: 15000,
      });

      if (data.status === "done") return data;
      if (data.status === "failed") {
        throw new Error(data.detail || "예측 실패");
      }
      // status === "running" → 계속 폴링
    } catch (e) {
      // 500 오류(예측 실패)만 전파, 나머지(404 포함)는 재시도
      if (e.response?.status === 500) throw e;
      console.warn("폴링 오류 (재시도):", e.response?.status ?? e.message);
    }
  }
}

/**
 * NiiVue에서 사용할 파일 URL 반환
 */
export function getFileUrl(subjectId, modality) {
  return `/api/files/${subjectId}/${modality}`;
}

/**
 * RAG 보고서 생성 요청
 */
export async function generateReport(recordId) {
  const { data } = await api.post(`/report/${recordId}`, null, {
    timeout: 10 * 60 * 1000, // 10분
  });
  return data.report;
}

/**
 * 예측 이력 조회
 */
export async function fetchHistory(skip = 0, limit = 50) {
  const { data } = await api.get("/history", { params: { skip, limit } });
  return data;
}

/**
 * 단건 이력 조회
 */
export async function fetchHistoryItem(recordId) {
  const { data } = await api.get(`/history/${recordId}`);
  return data;
}

/**
 * subject_id 디렉토리에서 실제 존재하는 모달리티·확장자 반환
 */
export async function fetchSubjectModalities(subjectId) {
  const { data } = await api.get(`/subjects/${subjectId}/modalities`);
  return data; // { modalities: [...], file_exts: {...} }
}

// ── 신규 고급 분석 API ───────────────────────────────────────────────────────

/**
 * ClinicalTrials.gov 임상시험 조회
 */
export async function fetchClinicalTrials(recordId) {
  const { data } = await api.get(`/trials/${recordId}`, { timeout: 20000 });
  return data; // { prediction, trials: [...], total }
}

/**
 * Radiogenomics 분자 마커 추정 (POST — 처음 요청 시 계산·저장)
 */
export async function fetchRadiogenomics(recordId) {
  const { data } = await api.post(`/radiogenomics/${recordId}`, null, {
    timeout: 15000,
  });
  return data; // { record_id, radiogenomics: {...} }
}

/**
 * MDT 다학제 협진 보고서 생성 (POST — 처음 요청 시 LLM 호출)
 */
export async function generateMDTReport(recordId) {
  const { data } = await api.post(`/mdt/${recordId}`, null, {
    timeout: 10 * 60 * 1000, // 최대 10분 (5 LLM 호출)
  });
  return data; // { record_id, mdt_report, opinions }
}

/**
 * MDT SSE 스트리밍 연결 반환 (EventSource)
 * 호출부에서 직접 onmessage/onerror 등록 필요
 */
export function openMDTStream(recordId) {
  return new EventSource(`/api/mdt/${recordId}/stream`);
}

/**
 * MDT What-if 가상 시나리오 채팅
 */
export async function chatWithMDT(recordId, question) {
  const { data } = await api.post(
    `/mdt/${recordId}/chat`,
    { question },
    { timeout: 60000 }
  );
  return data; // { question, answer }
}

/**
 * MDT 환자 설명 모드 — 평이한 한국어 번역
 */
export async function getPatientReport(recordId) {
  const { data } = await api.post(`/mdt/${recordId}/patient-mode`, null, {
    timeout: 60000,
  });
  return data; // { patient_report }
}

/**
 * 환자 케이스에 분석 결과 연결
 */
export async function setPatientInfo(recordId, { patientId, scanDate, scanLabel }) {
  const params = { patient_id: patientId };
  if (scanDate) params.scan_date = scanDate;
  if (scanLabel) params.scan_label = scanLabel;
  const { data } = await api.patch(`/history/${recordId}/patient`, null, { params });
  return data;
}

/**
 * 환자 종단 추적 타임라인 조회
 */
export async function fetchPatientTimeline(patientId) {
  const { data } = await api.get(`/patients/${encodeURIComponent(patientId)}/timeline`);
  return data; // { patient_id, timeline: [...], rano_assessments: [...] }
}
