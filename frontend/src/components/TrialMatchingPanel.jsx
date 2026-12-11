import { useState } from "react";
import { fetchClinicalTrials } from "../utils/api";

export default function TrialMatchingPanel({ recordId }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(false);
  const [expandedIdx, setExpandedIdx] = useState(null);

  const handleLoad = async () => {
    if (data) { setOpen((o) => !o); return; }
    setLoading(true);
    setError(null);
    try {
      const res = await fetchClinicalTrials(recordId);
      setData(res);
      setOpen(true);
    } catch (e) {
      setError("임상시험 조회 실패: " + e.message);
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
          <span className="text-cyan-400 text-sm">🔬</span>
          <span className="text-xs font-medium text-cyan-300">임상시험 매칭 (ClinicalTrials.gov)</span>
        </div>
        <div className="flex items-center gap-2">
          {loading && (
            <span className="w-3.5 h-3.5 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin" />
          )}
          {data && !loading && (
            <span className="text-[10px] text-gray-500">{open ? "▲" : "▼"}</span>
          )}
        </div>
      </button>

      {error && <p className="px-3 pb-2 text-xs text-red-400">{error}</p>}

      {open && data && (
        <div className="px-3 pb-3 border-t border-cyan-800/40 pt-2 space-y-2">
          {data.trials.length === 0 ? (
            <p className="text-xs text-gray-500 py-2 text-center">
              현재 모집 중인 관련 임상시험이 없습니다.
            </p>
          ) : (
            data.trials.map((trial, i) => (
              <div
                key={trial.nct_id}
                className="rounded bg-gray-800/60 border border-gray-700/60"
              >
                {/* 헤더 */}
                <button
                  onClick={() => setExpandedIdx(expandedIdx === i ? null : i)}
                  className="w-full text-left px-3 py-2 space-y-0.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs text-cyan-300 font-medium leading-snug flex-1">
                      {trial.title}
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      {trial.korea_site && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-blue-900/50 text-blue-300 border border-blue-700/50">
                          🇰🇷 한국
                        </span>
                      )}
                      <span className="text-[10px] text-gray-500">{expandedIdx === i ? "▲" : "▼"}</span>
                    </div>
                  </div>
                  <div className="flex gap-2 text-[10px] text-gray-500">
                    <span className="font-mono">{trial.nct_id}</span>
                    {trial.phase && trial.phase !== "N/A" && (
                      <span className="px-1 rounded bg-gray-700/60 text-gray-400">{trial.phase}</span>
                    )}
                    <span className="text-green-500/80">{trial.status}</span>
                  </div>
                </button>

                {/* 상세 (펼치기) */}
                {expandedIdx === i && (
                  <div className="px-3 pb-2 border-t border-gray-700/40 pt-2 space-y-2">
                    {trial.summary && (
                      <div>
                        <p className="text-[10px] text-gray-500 mb-0.5 uppercase tracking-wider">연구 요약</p>
                        <p className="text-xs text-gray-300 leading-relaxed">{trial.summary}</p>
                      </div>
                    )}
                    {trial.interventions && (
                      <div>
                        <p className="text-[10px] text-gray-500 mb-0.5 uppercase tracking-wider">주요 개입</p>
                        <p className="text-xs text-gray-400">{trial.interventions}</p>
                      </div>
                    )}
                    {trial.eligibility_snippet && (
                      <div>
                        <p className="text-[10px] text-gray-500 mb-0.5 uppercase tracking-wider">적격 기준 (일부)</p>
                        <p className="text-xs text-gray-400 leading-relaxed whitespace-pre-line">
                          {trial.eligibility_snippet}
                        </p>
                      </div>
                    )}
                    <a
                      href={trial.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-block text-xs text-cyan-400 hover:text-cyan-200 underline"
                    >
                      ClinicalTrials.gov에서 전체 정보 보기 →
                    </a>
                  </div>
                )}
              </div>
            ))
          )}
          <p className="text-[10px] text-gray-600 mt-1 text-right">
            출처: ClinicalTrials.gov | 임상 참여 여부는 담당 의사와 상의하세요
          </p>
        </div>
      )}
    </div>
  );
}
