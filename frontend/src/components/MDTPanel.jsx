import { useState, useRef, useEffect } from "react";
import { openMDTStream, chatWithMDT, getPatientReport } from "../utils/api";
import { printFullMDTReport, printSpecialtyReport } from "../utils/pdfExport";

/** LLM 응답에서 마크다운 기호 제거 */
function stripMarkdown(text) {
  if (!text) return text;
  return text
    .replace(/^#{1,6}\s*/gm, "")           // ## 헤더
    .replace(/\*\*([^*\n]+)\*\*/g, "$1")   // **굵게**
    .replace(/\*([^*\n]+)\*/g, "$1")       // *기울임*
    .replace(/^---+\s*$/gm, "")            // --- 구분선
    .replace(/^--+\s*$/gm, "")             // -- 구분선
    .replace(/`([^`]+)`/g, "$1")           // `코드`
    .replace(/\n{3,}/g, "\n\n")            // 연속 빈줄 정리
    .trim();
}

const SPECIALTY_ICONS = {
  radiology:          "🔬",
  neurosurgery:       "⚕️",
  radiation_oncology: "☢️",
  neuro_oncology:     "💊",
};

const SPECIALTY_LABELS = {
  radiology:          "신경방사선과",
  neurosurgery:       "신경외과",
  radiation_oncology: "방사선종양학과",
  neuro_oncology:     "신경종양내과",
};

const SPECIALTY_COLORS = {
  radiology:          "text-sky-400 border-sky-700/50 bg-sky-900/10",
  neurosurgery:       "text-green-400 border-green-700/50 bg-green-900/10",
  radiation_oncology: "text-orange-400 border-orange-700/50 bg-orange-900/10",
  neuro_oncology:     "text-pink-400 border-pink-700/50 bg-pink-900/10",
};

const ROLE_ORDER = ["radiology", "neurosurgery", "radiation_oncology", "neuro_oncology"];

const PHASE_LABELS = {
  rag:       "RAG 가이드라인 조회 중...",
  round1:    "Round 1: 1차 소견 생성 중...",
  round2:    "Round 2: 상호 검토 중...",
  synthesis: "최종 종합 치료 계획 작성 중...",
};

/** 작은 PDF 출력 버튼 */
function PdfButton({ onClick, label = "PDF" }) {
  return (
    <button
      onClick={(e) => { e.stopPropagation(); onClick(); }}
      title={`${label} 출력`}
      className="ml-auto flex-shrink-0 flex items-center gap-0.5 px-1.5 py-0.5
                 rounded text-[9px] font-medium border
                 border-gray-600/60 text-gray-400 hover:border-gray-400 hover:text-gray-200
                 transition-colors bg-transparent"
    >
      📄 PDF
    </button>
  );
}

function OpinionCard({ role, text, mdtReport, subjectId, animating }) {
  const [open, setOpen] = useState(false);
  const icon     = SPECIALTY_ICONS[role]  ?? "👨‍⚕️";
  const label    = SPECIALTY_LABELS[role] ?? role;
  const colorCls = SPECIALTY_COLORS[role] ?? "text-gray-400 border-gray-700 bg-gray-800/30";
  const preview  = text.slice(0, 90) + (text.length > 90 ? "..." : "");

  return (
    <div
      className={`rounded border ${colorCls} p-2.5 transition-all duration-500 ${
        animating ? "opacity-0 translate-y-1" : "opacity-100 translate-y-0"
      }`}
    >
      <button onClick={() => setOpen((o) => !o)} className="w-full text-left">
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-medium">{icon} {label}</span>
          <span className="text-[10px] text-gray-500 ml-auto">{open ? "▲" : "▼"}</span>
        </div>
        {!open && (
          <p className="text-[10px] text-gray-500 mt-0.5 leading-snug">{preview}</p>
        )}
      </button>
      {open && (
        <div className="mt-2 border-t border-current/20 pt-2 space-y-2">
          <p className="text-xs text-gray-300 leading-relaxed whitespace-pre-wrap">{text}</p>
          {mdtReport && (
            <div className="flex justify-end">
              <PdfButton
                onClick={() => printSpecialtyReport(role, text, mdtReport, subjectId)}
                label={`${label} 소견`}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function SynthesisSection({ text }) {
  if (!text) return null;
  const lines = text.split("\n").filter(Boolean);
  return (
    <div className="rounded border border-indigo-700/60 bg-indigo-900/10 p-3 space-y-2">
      <p className="text-[10px] text-indigo-400 uppercase tracking-wider font-bold">다학제 협진 종합</p>
      <div className="text-xs text-gray-300 leading-relaxed space-y-1">
        {lines.map((line, i) => {
          const bold    = line.startsWith("**") || line.startsWith("##");
          const cleaned = line.replace(/^#{1,3}\s+/, "").replace(/\*\*(.*?)\*\*/g, "$1");
          return bold
            ? <p key={i} className="font-semibold text-indigo-200">{cleaned}</p>
            : <p key={i}>{cleaned}</p>;
        })}
      </div>
    </div>
  );
}

/** 스트리밍 중 단계 표시 바 */
function PhaseBar({ phase }) {
  const phases = ["rag", "round1", "round2", "synthesis"];
  const idx    = phases.indexOf(phase);
  return (
    <div className="flex items-center gap-1.5 py-1.5 px-1">
      {phases.map((p, i) => (
        <div key={p} className="flex items-center gap-1">
          <div
            className={`w-1.5 h-1.5 rounded-full transition-colors duration-300 ${
              i < idx  ? "bg-indigo-500" :
              i === idx ? "bg-indigo-300 animate-pulse" :
              "bg-gray-700"
            }`}
          />
          {i < phases.length - 1 && (
            <div className={`w-4 h-px ${i < idx ? "bg-indigo-600" : "bg-gray-700"}`} />
          )}
        </div>
      ))}
      <span className="text-[10px] text-indigo-400 ml-1">
        {PHASE_LABELS[phase] ?? "처리 중..."}
      </span>
    </div>
  );
}

/** 환자 설명 모드 섹션 */
function PatientModeSection({ recordId, mdtDone }) {
  const [on,      setOn]      = useState(false);
  const [report,  setReport]  = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState(null);

  const toggle = async () => {
    if (!mdtDone) return;
    const next = !on;
    setOn(next);
    if (next && !report && !loading) {
      setLoading(true);
      setError(null);
      try {
        const res = await getPatientReport(recordId);
        setReport(res.patient_report);
      } catch (e) {
        setError("환자 설명 생성 실패: " + (e.response?.data?.detail || e.message));
        setOn(false);
      } finally {
        setLoading(false);
      }
    }
  };

  if (!mdtDone) return null;

  return (
    <div className="rounded border border-teal-700/50 bg-teal-900/10">
      <button
        onClick={toggle}
        disabled={loading}
        className="w-full flex items-center gap-2 px-3 py-2 text-left"
      >
        <span className="text-teal-400 text-sm">👤</span>
        <span className="text-xs font-medium text-teal-300">환자/보호자 설명 모드</span>
        {loading && (
          <span className="w-3 h-3 border-2 border-teal-400 border-t-transparent rounded-full animate-spin ml-1" />
        )}
        {!loading && report && (
          <span className="text-[10px] text-gray-500 ml-auto">{on ? "▲" : "▼"}</span>
        )}
        {!loading && !report && (
          <span className="text-[10px] text-gray-500 ml-auto">AI 평이한 번역</span>
        )}
      </button>

      {error && <p className="px-3 pb-2 text-xs text-red-400">{error}</p>}

      {on && report && (
        <div className="px-3 pb-3 border-t border-teal-800/40 pt-2">
          <p className="text-xs text-teal-100 leading-relaxed whitespace-pre-wrap">{stripMarkdown(report)}</p>
        </div>
      )}
    </div>
  );
}

/** 온톨로지 추론 패널 (차감별 진단 + 플래그) */
function OntologyPanel({ diffDx }) {
  const [open, setOpen] = useState(false);
  if (!diffDx || !diffDx.primary) return null;

  const { primary, differentials = [], ontology_flags = {}, reasoning_path = [],
          snomed_findings = [], treatment_recommendation = [], disclaimer } = diffDx;

  const TUMOR_COLORS = {
    GLI: "text-sky-400 border-sky-700/40 bg-sky-900/10",
    MEN: "text-green-400 border-green-700/40 bg-green-900/10",
    MET: "text-orange-400 border-orange-700/40 bg-orange-900/10",
  };
  const primaryColor = TUMOR_COLORS[primary.tumor_type] || "text-gray-400 border-gray-700 bg-gray-800/20";

  const FLAG_LABELS = {
    hasHighEnhancement:    { label: "조영증강↑", color: "bg-red-900/50 text-red-300 border-red-700/40" },
    hasSignificantNecrosis:{ label: "괴사↑",     color: "bg-orange-900/50 text-orange-300 border-orange-700/40" },
    hasExtensiveEdema:     { label: "부종↑",     color: "bg-yellow-900/50 text-yellow-300 border-yellow-700/40" },
    isMultipleLesions:     { label: "다발성",    color: "bg-purple-900/50 text-purple-300 border-purple-700/40" },
    suggestsRingEnhancement:{ label: "Ring패턴", color: "bg-pink-900/50 text-pink-300 border-pink-700/40" },
    isLargeTumor:          { label: "대형",      color: "bg-gray-700/60 text-gray-300 border-gray-600/40" },
  };
  const activeFlags = Object.entries(FLAG_LABELS).filter(([k]) => ontology_flags[k]);

  const confBadge = {
    high:     "bg-green-900/50 text-green-300 border-green-700/40",
    moderate: "bg-yellow-900/50 text-yellow-300 border-yellow-700/40",
    low:      "bg-red-900/50 text-red-300 border-red-700/40",
  }[primary.confidence_level] || "bg-gray-700 text-gray-300";

  return (
    <div className="rounded border border-cyan-800/50 bg-cyan-900/10">
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center gap-2 px-3 py-2 text-left"
      >
        <span className="text-cyan-400 text-sm">🧬</span>
        <span className="text-xs font-medium text-cyan-300">온톨로지 추론 (OWL 차감별 진단)</span>
        <span className="text-[10px] text-gray-500 ml-auto">
          {open ? "▲" : "▼"}
        </span>
      </button>

      {open && (
        <div className="px-3 pb-3 border-t border-cyan-800/40 pt-2 space-y-3">
          {/* 1차 진단 카드 */}
          <div className={`rounded border ${primaryColor} p-2.5`}>
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-[10px] font-bold uppercase tracking-wider text-gray-500">1차 진단</span>
              <span className="text-xs font-semibold">{primary.tumor_type}</span>
              <span className={`text-[9px] border rounded px-1.5 py-0.5 ${confBadge}`}>
                {primary.confidence_level}
              </span>
              <span className="text-[10px] text-gray-400 ml-auto">
                {(primary.probability * 100).toFixed(0)}%
              </span>
            </div>
            <div className="text-[10px] text-gray-500 mt-0.5 font-mono">
              NCIt:{primary.nci_code} · SCT:{primary.sct_id}
            </div>
            {primary.supporting_rules?.length > 0 && (
              <div className="mt-1.5 space-y-0.5">
                {primary.supporting_rules.map((r, i) => (
                  <p key={i} className="text-[10px] text-cyan-300/80 leading-snug">✓ {r}</p>
                ))}
              </div>
            )}
            {primary.opposing_rules?.length > 0 && (
              <div className="mt-1 space-y-0.5">
                {primary.opposing_rules.map((r, i) => (
                  <p key={i} className="text-[10px] text-orange-300/80 leading-snug">✗ {r}</p>
                ))}
              </div>
            )}
          </div>

          {/* 감별 후보 */}
          {differentials.length > 0 && (
            <div className="space-y-1">
              <p className="text-[10px] text-gray-500 uppercase tracking-wider">감별 진단 후보</p>
              {differentials.map((d) => {
                const dc = TUMOR_COLORS[d.tumor_type] || "text-gray-400 border-gray-700 bg-gray-800/20";
                return (
                  <div key={d.tumor_type} className={`rounded border ${dc} px-2 py-1.5 flex items-center gap-2`}>
                    <span className="text-xs font-medium">{d.tumor_type}</span>
                    <span className="text-[10px] text-gray-400">{(d.probability * 100).toFixed(0)}%</span>
                    <span className="text-[9px] text-gray-500 font-mono ml-auto">NCIt:{d.nci_code}</span>
                  </div>
                );
              })}
            </div>
          )}

          {/* 온톨로지 플래그 */}
          {activeFlags.length > 0 && (
            <div>
              <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">영상 플래그</p>
              <div className="flex flex-wrap gap-1">
                {activeFlags.map(([key, { label, color }]) => (
                  <span key={key} className={`text-[9px] border rounded px-1.5 py-0.5 ${color}`}>
                    {label}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* SNOMED CT 소견 */}
          {snomed_findings.length > 0 && (
            <div>
              <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">SNOMED CT 소견</p>
              <div className="space-y-0.5">
                {snomed_findings.map((f, i) => (
                  <p key={i} className="text-[10px] text-gray-400 font-mono">{f}</p>
                ))}
              </div>
            </div>
          )}

          {/* NCI 치료 권고 */}
          {treatment_recommendation.length > 0 && (
            <div>
              <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">NCI 치료 권고</p>
              <div className="space-y-0.5">
                {treatment_recommendation.map((t, i) => (
                  <p key={i} className="text-[10px] text-cyan-400/80 font-mono">{t}</p>
                ))}
              </div>
            </div>
          )}

          {/* 추론 경로 토글 */}
          {reasoning_path.length > 0 && (
            <details className="text-[10px]">
              <summary className="cursor-pointer text-gray-600 hover:text-gray-400 select-none">
                추론 경로 보기 ({reasoning_path.length}단계)
              </summary>
              <div className="mt-1.5 space-y-0.5 pl-2 border-l border-gray-700">
                {reasoning_path.map((step, i) => (
                  <p key={i} className="text-gray-500 leading-snug font-mono">{step}</p>
                ))}
              </div>
            </details>
          )}

          {disclaimer && (
            <p className="text-[9px] text-gray-600 leading-snug">{disclaimer}</p>
          )}
        </div>
      )}
    </div>
  );
}

/** What-if 가상 시나리오 채팅 */
function WhatIfChat({ recordId, mdtDone }) {
  const [messages, setMessages] = useState([]);
  const [input,    setInput]    = useState("");
  const [loading,  setLoading]  = useState(false);
  const bottomRef = useRef(null);

  if (!mdtDone) return null;

  const send = async () => {
    const q = input.trim();
    if (!q || loading) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    setLoading(true);
    try {
      const res = await chatWithMDT(recordId, q);
      setMessages((m) => [...m, { role: "assistant", text: res.answer }]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        { role: "error", text: "응답 오류: " + (e.response?.data?.detail || e.message) },
      ]);
    } finally {
      setLoading(false);
      setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), 100);
    }
  };

  return (
    <div className="rounded border border-violet-700/50 bg-violet-900/10">
      <div className="flex items-center gap-2 px-3 py-2 border-b border-violet-800/40">
        <span className="text-violet-400 text-sm">💬</span>
        <span className="text-xs font-medium text-violet-300">가상 시나리오 채팅 (What-if)</span>
        <span className="text-[10px] text-gray-500 ml-auto">MDT 컨텍스트 유지</span>
      </div>

      {messages.length > 0 && (
        <div className="max-h-48 overflow-y-auto px-3 py-2 space-y-2">
          {messages.map((m, i) => (
            <div key={i} className={`text-xs leading-relaxed ${
              m.role === "user"      ? "text-violet-200 font-medium" :
              m.role === "assistant" ? "text-gray-300" :
              "text-red-400"
            }`}>
              {m.role === "user" && <span className="text-[10px] text-violet-500 mr-1">Q.</span>}
              {m.role === "assistant" && <span className="text-[10px] text-gray-500 mr-1">A.</span>}
              <span className="whitespace-pre-wrap">{m.role === "assistant" ? stripMarkdown(m.text) : m.text}</span>
            </div>
          ))}
          {loading && (
            <div className="flex items-center gap-1.5 text-[10px] text-gray-500">
              <span className="w-2.5 h-2.5 border border-violet-400 border-t-transparent rounded-full animate-spin" />
              AI 응답 중...
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      )}

      <div className="flex gap-2 px-3 py-2 border-t border-violet-800/40">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && send()}
          placeholder="예: 항암 치료를 먼저 한다면? 수술 위험도는?"
          className="flex-1 bg-gray-900 border border-gray-700 rounded px-2.5 py-1.5
                     text-xs text-gray-200 placeholder-gray-600
                     focus:outline-none focus:border-violet-500 transition-colors"
        />
        <button
          onClick={send}
          disabled={!input.trim() || loading}
          className="px-2.5 py-1.5 rounded bg-violet-700 hover:bg-violet-600
                     disabled:opacity-40 disabled:cursor-not-allowed
                     text-white text-xs font-medium transition-colors"
        >
          전송
        </button>
      </div>
    </div>
  );
}

export default function MDTPanel({ recordId, subjectId }) {
  const [opinions,    setOpinions]    = useState(null); // { role: text }
  const [synthesis,   setSynthesis]   = useState(null);
  const [mdtReport,   setMdtReport]   = useState("");
  const [loading,     setLoading]     = useState(false);
  const [error,       setError]       = useState(null);
  const [open,        setOpen]        = useState(false);
  const [diffDx,      setDiffDx]      = useState(null); // 온톨로지 차감별 진단

  // 스트리밍 전용 state
  const [streamPhase,    setStreamPhase]    = useState(null);
  const [appearedRoles,  setAppearedRoles]  = useState(new Set());
  const [streamOpinions, setStreamOpinions] = useState({});

  const esSrc = useRef(null);
  const isDone = Boolean(mdtReport);

  // 케이스 전환 시 상태 초기화
  useEffect(() => {
    setOpinions(null);
    setSynthesis(null);
    setMdtReport("");
    setLoading(false);
    setError(null);
    setOpen(false);
    setDiffDx(null);
    setStreamPhase(null);
    setAppearedRoles(new Set());
    setStreamOpinions({});
    if (esSrc.current) { esSrc.current.close(); esSrc.current = null; }
  }, [recordId]);

  const extractSynthesis = (full) => {
    const idx = full.indexOf("## ✅ 최종 종합 치료 계획");
    if (idx !== -1) {
      const afterHeader  = full.indexOf("\n", idx) + 1;
      const disclaimerIdx = full.indexOf("\n\n---\n⚠️", afterHeader);
      return full.slice(afterHeader, disclaimerIdx !== -1 ? disclaimerIdx : undefined).trim();
    }
    return full.slice(-800);
  };

  const handleGenerate = () => {
    if (opinions) { setOpen((o) => !o); return; }
    if (loading)  return;

    setLoading(true);
    setError(null);
    setStreamPhase(null);
    setStreamOpinions({});
    setAppearedRoles(new Set());

    const es = openMDTStream(recordId);
    esSrc.current = es;

    es.onmessage = (e) => {
      const event = JSON.parse(e.data);

      if (event.type === "phase") {
        setStreamPhase(event.phase);
      } else if (event.type === "round1") {
        const role = event.role;
        setStreamOpinions((prev) => ({ ...prev, [role]: event.text }));
        setTimeout(() => {
          setAppearedRoles((prev) => new Set([...prev, role]));
        }, 50);
        setOpen(true);
      } else if (event.type === "round2") {
        // round2는 별도 표시 없이 complete에서 mdtReport에 포함됨
      } else if (event.type === "complete") {
        setOpinions(event.opinions || {});
        setMdtReport(event.mdt_report || "");
        setSynthesis(extractSynthesis(event.mdt_report || ""));
        if (event.differential_diagnosis) setDiffDx(event.differential_diagnosis);
        setStreamPhase(null);
        setLoading(false);
        setOpen(true);
        es.close();
      } else if (event.type === "error") {
        setError("MDT 생성 실패: " + event.message);
        setLoading(false);
        es.close();
      }
    };

    es.onerror = () => {
      if (loading) {
        setError("SSE 연결 오류 — 잠시 후 다시 시도하세요.");
        setLoading(false);
      }
      es.close();
    };
  };

  const handleFullPdf = () =>
    printFullMDTReport(mdtReport, opinions, subjectId || "");

  // 렌더링용 opinions: 완성된 경우엔 opinions, 스트리밍 중엔 streamOpinions
  const displayOpinions = opinions || streamOpinions;

  return (
    <div className="rounded-lg border border-indigo-800/60 bg-indigo-900/10 space-y-0">
      {/* 헤더 버튼 */}
      <button
        onClick={handleGenerate}
        disabled={loading && !open}
        className="w-full flex items-center justify-between px-3 py-2.5 text-left"
      >
        <div className="flex items-center gap-2">
          <span className="text-indigo-400 text-sm">🏥</span>
          <span className="text-xs font-medium text-indigo-300">다학제 협진 (MDT) 보고서</span>
          {!opinions && !loading && (
            <span className="text-[10px] text-gray-500">4개 전문과 AI</span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {loading && (
            <div className="flex items-center gap-1.5">
              <span className="w-3.5 h-3.5 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
              <span className="text-[10px] text-indigo-400">분석 중...</span>
            </div>
          )}
          {opinions && !loading && (
            <span className="text-[10px] text-gray-500">{open ? "▲" : "▼"}</span>
          )}
        </div>
      </button>

      {error && <p className="px-3 pb-2 text-xs text-red-400">{error}</p>}

      {/* 스트리밍 단계 표시 */}
      {loading && streamPhase && (
        <div className="px-3 pb-1">
          <PhaseBar phase={streamPhase} />
        </div>
      )}

      {open && Object.keys(displayOpinions).length > 0 && (
        <div className="px-3 pb-3 border-t border-indigo-800/40 pt-2 space-y-2">
          {/* 전체 PDF 버튼 — 완료 시에만 */}
          {isDone && (
            <div className="flex justify-end">
              <button
                onClick={handleFullPdf}
                className="flex items-center gap-1 px-2.5 py-1 rounded
                           text-[10px] font-medium border border-indigo-600/60
                           text-indigo-300 hover:border-indigo-400 hover:text-indigo-100
                           transition-colors bg-indigo-900/20"
              >
                📄 전체 MDT 보고서 PDF
              </button>
            </div>
          )}

          {/* 전문과별 소견 카드 — 스트리밍 중 순차 등장 */}
          {ROLE_ORDER.map((role) => {
            const text = displayOpinions[role];
            if (!text) return null;
            const animating = !appearedRoles.has(role) && loading;
            return (
              <OpinionCard
                key={role}
                role={role}
                text={text}
                mdtReport={isDone ? mdtReport : null}
                subjectId={subjectId}
                animating={animating}
              />
            );
          })}

          {/* 통합 종합 소견 */}
          {synthesis && <SynthesisSection text={synthesis} />}

          {/* 온톨로지 차감별 진단 */}
          {diffDx && <OntologyPanel diffDx={diffDx} />}

          {/* 완성 후: 환자 설명 모드 + What-if 채팅 */}
          {isDone && (
            <>
              <PatientModeSection recordId={recordId} mdtDone={isDone} />
              <WhatIfChat recordId={recordId} mdtDone={isDone} />
            </>
          )}

          <p className="text-[10px] text-gray-600 text-right mt-1">
            ⚠️ AI 생성 보고서 — 임상 사용 금지
          </p>
        </div>
      )}
    </div>
  );
}
