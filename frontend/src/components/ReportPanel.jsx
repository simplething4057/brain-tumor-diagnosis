import { useState } from "react";
import { generateReport } from "../utils/api";

function stripMarkdown(text) {
  return text
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/\*(.*?)\*/g, "$1")
    .replace(/^---\s*$/gm, "──────────");
}

export default function ReportPanel({ recordId }) {
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(false);

  const handleLoad = async () => {
    if (report) { setOpen((o) => !o); return; }
    setLoading(true);
    setError(null);
    try {
      const text = await generateReport(recordId);
      setReport(text);
      setOpen(true);
    } catch (e) {
      setError("보고서 생성 실패: " + e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-lg border border-cyan-800/60 bg-cyan-900/10">
      <button
        onClick={handleLoad}
        disabled={loading}
        className="w-full flex items-center justify-between px-3 py-2.5 text-left"
      >
        <div className="flex items-center gap-2">
          <span className="text-cyan-400 text-sm">📄</span>
          <span className="text-xs font-medium text-cyan-300">방사선 소견 보고서 (RAG+LLM)</span>
        </div>
        <div className="flex items-center gap-2">
          {loading && (
            <span className="w-3.5 h-3.5 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin" />
          )}
          {report && !loading && (
            <span className="text-[10px] text-cyan-400 font-mono">완료</span>
          )}
          <span className="text-gray-500 text-xs">{open ? "▲" : "▼"}</span>
        </div>
      </button>

      {error && (
        <p className="px-3 pb-2 text-[11px] text-red-400">{error}</p>
      )}

      {open && report && (
        <div className="px-3 pb-3 space-y-2">
          <div className="rounded bg-gray-800/60 border border-gray-700 p-3">
            <p className="text-xs text-gray-300 leading-relaxed whitespace-pre-wrap">
              {stripMarkdown(report)}
            </p>
          </div>
          <p className="text-[10px] text-gray-600">
            ⚠ AI 생성 보고서 — 임상 사용 금지. 전문의 판단 우선.
          </p>
        </div>
      )}
    </div>
  );
}
