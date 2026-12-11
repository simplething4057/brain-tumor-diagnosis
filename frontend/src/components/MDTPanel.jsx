import { useState } from "react";
import { generateMDTReport } from "../utils/api";

const SPECIALTY_ICONS = {
  radiology: "🔬",
  neurosurgery: "⚕️",
  radiation_oncology: "☢️",
  neuro_oncology: "💊",
};

const SPECIALTY_LABELS = {
  radiology: "신경방사선과",
  neurosurgery: "신경외과",
  radiation_oncology: "방사선종양학과",
  neuro_oncology: "신경종양내과",
};

const SPECIALTY_COLORS = {
  radiology:          "text-sky-400 border-sky-700/50 bg-sky-900/10",
  neurosurgery:       "text-green-400 border-green-700/50 bg-green-900/10",
  radiation_oncology: "text-orange-400 border-orange-700/50 bg-orange-900/10",
  neuro_oncology:     "text-pink-400 border-pink-700/50 bg-pink-900/10",
};

function OpinionCard({ role, text }) {
  const [open, setOpen] = useState(false);
  const icon = SPECIALTY_ICONS[role] ?? "👨‍⚕️";
  const label = SPECIALTY_LABELS[role] ?? role;
  const colorCls = SPECIALTY_COLORS[role] ?? "text-gray-400 border-gray-700 bg-gray-800/30";
  const preview = text.slice(0, 90) + (text.length > 90 ? "..." : "");

  return (
    <div className={`rounded border ${colorCls} p-2.5`}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full text-left"
      >
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium">{icon} {label}</span>
          <span className="text-[10px] text-gray-500">{open ? "▲" : "▼"}</span>
        </div>
        {!open && (
          <p className="text-[10px] text-gray-500 mt-0.5 leading-snug">{preview}</p>
        )}
      </button>
      {open && (
        <div className="mt-2 border-t border-current/20 pt-2">
          <p className="text-xs text-gray-300 leading-relaxed whitespace-pre-wrap">{text}</p>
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
          const bold = line.startsWith("**") || line.startsWith("##");
          const cleaned = line.replace(/^#{1,3}\s+/, "").replace(/\*\*(.*?)\*\*/g, "$1");
          return bold
            ? <p key={i} className="font-semibold text-indigo-200">{cleaned}</p>
            : <p key={i}>{cleaned}</p>;
        })}
      </div>
    </div>
  );
}

export default function MDTPanel({ recordId }) {
  const [opinions, setOpinions] = useState(null);
  const [synthesis, setSynthesis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(false);

  const handleGenerate = async () => {
    if (opinions) { setOpen((o) => !o); return; }
    setLoading(true);
    setError(null);
    try {
      const res = await generateMDTReport(recordId);
      setOpinions(res.opinions || {});
      // synthesis를 mdt_report에서 추출
      const full = res.mdt_report || "";
      const synthMatch = full.match(/## \[다학제 협진 종합\]\n([\s\S]*?)(?:---|$)/);
      setSynthesis(synthMatch ? synthMatch[1].trim() : full.slice(-800));
      setOpen(true);
    } catch (e) {
      setError("MDT 보고서 생성 실패: " + e.message);
    } finally {
      setLoading(false);
    }
  };

  const roleOrder = ["radiology", "neurosurgery", "radiation_oncology", "neuro_oncology"];

  return (
    <div className="rounded-lg border border-indigo-800/60 bg-indigo-900/10">
      <button
        onClick={handleGenerate}
        disabled={loading}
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
              <span className="text-[10px] text-indigo-400">생성 중 (약 1-2분)...</span>
            </div>
          )}
          {opinions && !loading && (
            <span className="text-[10px] text-gray-500">{open ? "▲" : "▼"}</span>
          )}
        </div>
      </button>

      {error && <p className="px-3 pb-2 text-xs text-red-400">{error}</p>}

      {open && opinions && (
        <div className="px-3 pb-3 border-t border-indigo-800/40 pt-2 space-y-2">
          {/* 각 전문과 의견 카드 */}
          {roleOrder.map((role) =>
            opinions[role] ? (
              <OpinionCard key={role} role={role} text={opinions[role]} />
            ) : null
          )}

          {/* 통합 소견 */}
          {synthesis && <SynthesisSection text={synthesis} />}

          <p className="text-[10px] text-gray-600 text-right mt-1">
            ⚠️ AI 생성 보고서 — 임상 사용 금지
          </p>
        </div>
      )}
    </div>
  );
}
