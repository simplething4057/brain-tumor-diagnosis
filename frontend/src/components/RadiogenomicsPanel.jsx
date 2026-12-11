import { useState } from "react";
import { fetchRadiogenomics } from "../utils/api";

const CONF_STYLE = {
  high:     "text-green-400",
  moderate: "text-yellow-400",
  low:      "text-orange-400",
};

const CONF_LABEL = {
  high:     "신뢰 높음",
  moderate: "보통",
  low:      "낮음",
};

function ProbBar({ prob, label, color = "bg-indigo-500" }) {
  return (
    <div className="space-y-0.5">
      <div className="flex justify-between text-[10px] text-gray-400">
        <span>{label}</span>
        <span>{(prob * 100).toFixed(0)}%</span>
      </div>
      <div className="h-1.5 bg-gray-700 rounded-full">
        <div
          className={`h-1.5 rounded-full ${color} transition-all duration-500`}
          style={{ width: `${prob * 100}%` }}
        />
      </div>
    </div>
  );
}

export default function RadiogenomicsPanel({ recordId }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(false);

  const handleLoad = async () => {
    if (data) { setOpen((o) => !o); return; }
    setLoading(true);
    setError(null);
    try {
      const res = await fetchRadiogenomics(recordId);
      setData(res.radiogenomics);
      setOpen(true);
    } catch (e) {
      setError("방사선유전자 분석 실패: " + e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-lg border border-purple-800/60 bg-purple-900/10">
      <button
        onClick={handleLoad}
        disabled={loading}
        className="w-full flex items-center justify-between px-3 py-2.5 text-left"
      >
        <div className="flex items-center gap-2">
          <span className="text-purple-400 text-sm">🧬</span>
          <span className="text-xs font-medium text-purple-300">방사선유전자 표현형 (Radiogenomics)</span>
        </div>
        <div className="flex items-center gap-2">
          {loading && (
            <span className="w-3.5 h-3.5 border-2 border-purple-400 border-t-transparent rounded-full animate-spin" />
          )}
          {data && !loading && (
            <span className="text-[10px] text-gray-500">{open ? "▲" : "▼"}</span>
          )}
        </div>
      </button>

      {error && (
        <p className="px-3 pb-2 text-xs text-red-400">{error}</p>
      )}

      {open && data && (
        <div className="px-3 pb-3 space-y-3 border-t border-purple-800/40 pt-2">
          {/* 등급 추정 */}
          <div className="bg-gray-800/60 rounded p-2.5">
            <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">WHO 등급 추정</p>
            <p className="text-xs text-purple-300 font-medium">{data.grade_estimate}</p>
            <ProbBar
              prob={data.grade_probability}
              label="등급 추정 신뢰도"
              color="bg-purple-500"
            />
          </div>

          {/* 분자 마커 */}
          {data.molecular_estimates?.map((est, i) => (
            <div key={i} className="bg-gray-800/60 rounded p-2.5 space-y-1.5">
              <div className="flex items-start justify-between">
                <p className="text-[10px] text-gray-400 uppercase tracking-wider">{est.marker}</p>
                <span className={`text-[10px] ${CONF_STYLE[est.confidence_band] ?? "text-gray-400"}`}>
                  신뢰도: {CONF_LABEL[est.confidence_band] ?? est.confidence_band}
                </span>
              </div>
              <p className="text-xs text-white font-medium">{est.prediction}</p>
              <ProbBar
                prob={est.probability}
                label="추정 확률"
                color={
                  est.confidence_band === "high" ? "bg-green-500"
                    : est.confidence_band === "moderate" ? "bg-yellow-500"
                    : "bg-orange-500"
                }
              />
              <p className="text-[10px] text-gray-600 italic">{est.literature_basis}</p>
            </div>
          ))}

          {/* 면책 조항 */}
          <div className="rounded px-2.5 py-2 bg-orange-900/20 border border-orange-800/40">
            <p className="text-[10px] text-orange-300 leading-relaxed">{data.disclaimer}</p>
          </div>
        </div>
      )}
    </div>
  );
}
