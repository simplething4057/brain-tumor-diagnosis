import { useState } from "react";
import { setPatientInfo, fetchPatientTimeline } from "../utils/api";

const RANO_STYLE = {
  CR: "text-green-400 bg-green-900/30 border-green-700",
  PR: "text-blue-400 bg-blue-900/30 border-blue-700",
  SD: "text-yellow-400 bg-yellow-900/30 border-yellow-700",
  PD: "text-red-400 bg-red-900/30 border-red-700",
};

function VolumeTrend({ timeline }) {
  if (timeline.length < 2) return null;
  const max = Math.max(...timeline.map((t) => t.volume_ml), 0.1);
  const w = 100;
  const h = 50;
  const pts = timeline.map((t, i) => {
    const x = (i / (timeline.length - 1)) * w;
    const y = h - (t.volume_ml / max) * (h - 6);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  return (
    <div className="rounded bg-gray-800/60 p-2.5">
      <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1.5">부피 추세</p>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-12">
        <polyline
          points={pts.join(" ")}
          fill="none"
          stroke="#818cf8"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
        {timeline.map((t, i) => {
          const x = (i / (timeline.length - 1)) * w;
          const y = h - (t.volume_ml / max) * (h - 6);
          return (
            <circle key={i} cx={x} cy={y} r="2" fill="#818cf8" />
          );
        })}
      </svg>
      <div className="flex justify-between text-[10px] text-gray-600 mt-0.5">
        <span>{timeline[0]?.scan_label}</span>
        <span>{timeline[timeline.length - 1]?.scan_label}</span>
      </div>
    </div>
  );
}

export default function LongitudinalPanel({ recordId }) {
  const [open, setOpen] = useState(false);
  const [patientId, setPatientId] = useState("");
  const [scanDate, setScanDate] = useState("");
  const [scanLabel, setScanLabel] = useState("");
  const [linking, setLinking] = useState(false);
  const [timeline, setTimeline] = useState(null);
  const [rano, setRano] = useState([]);
  const [linkError, setLinkError] = useState(null);

  const handleLink = async () => {
    if (!patientId.trim()) return;
    setLinking(true);
    setLinkError(null);
    try {
      await setPatientInfo(recordId, {
        patientId: patientId.trim(),
        scanDate: scanDate || undefined,
        scanLabel: scanLabel || undefined,
      });
      const res = await fetchPatientTimeline(patientId.trim());
      setTimeline(res.timeline);
      setRano(res.rano_assessments);
    } catch (e) {
      setLinkError("연결 실패: " + e.message);
    } finally {
      setLinking(false);
    }
  };

  return (
    <div className="rounded-lg border border-teal-800/60 bg-teal-900/10">
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between px-3 py-2.5 text-left"
      >
        <div className="flex items-center gap-2">
          <span className="text-teal-400 text-sm">📈</span>
          <span className="text-xs font-medium text-teal-300">종단 추적 (Longitudinal)</span>
        </div>
        <span className="text-[10px] text-gray-500">{open ? "▲" : "▼"}</span>
      </button>

      {open && (
        <div className="px-3 pb-3 border-t border-teal-800/40 pt-2 space-y-2">
          {/* 환자 연결 폼 */}
          <div className="space-y-1.5">
            <p className="text-[10px] text-gray-500 uppercase tracking-wider">환자 케이스 연결</p>
            <input
              type="text"
              placeholder="환자 ID (예: PT-001)"
              value={patientId}
              onChange={(e) => setPatientId(e.target.value)}
              className="w-full text-xs bg-gray-800 border border-gray-700 rounded px-2 py-1.5 text-gray-200 placeholder-gray-600 focus:border-teal-600 focus:outline-none"
            />
            <div className="flex gap-1.5">
              <input
                type="date"
                value={scanDate}
                onChange={(e) => setScanDate(e.target.value)}
                className="flex-1 text-xs bg-gray-800 border border-gray-700 rounded px-2 py-1.5 text-gray-200 focus:border-teal-600 focus:outline-none"
              />
              <input
                type="text"
                placeholder="라벨 (예: Baseline)"
                value={scanLabel}
                onChange={(e) => setScanLabel(e.target.value)}
                className="flex-1 text-xs bg-gray-800 border border-gray-700 rounded px-2 py-1.5 text-gray-200 placeholder-gray-600 focus:border-teal-600 focus:outline-none"
              />
            </div>
            <button
              onClick={handleLink}
              disabled={linking || !patientId.trim()}
              className="w-full py-1.5 rounded text-xs font-medium transition border border-teal-600 text-teal-400 hover:bg-teal-600 hover:text-white disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {linking ? "연결 중..." : "케이스에 연결 & 타임라인 조회"}
            </button>
            {linkError && <p className="text-xs text-red-400">{linkError}</p>}
          </div>

          {/* 타임라인 결과 */}
          {timeline && timeline.length > 0 && (
            <div className="space-y-2 border-t border-teal-800/30 pt-2">
              <p className="text-[10px] text-gray-500 uppercase tracking-wider">
                환자 {patientId} — {timeline.length}개 스캔
              </p>

              <VolumeTrend timeline={timeline} />

              {/* RANO 평가 */}
              {rano.length > 0 && (
                <div className="space-y-1">
                  <p className="text-[10px] text-gray-500 uppercase tracking-wider">RANO 반응 평가</p>
                  {rano.map((a, i) => (
                    <div
                      key={i}
                      className={`flex items-center justify-between rounded px-2.5 py-1.5 border text-xs ${
                        RANO_STYLE[a.rano_response] ?? "text-gray-400 bg-gray-800 border-gray-700"
                      }`}
                    >
                      <div>
                        <span className="font-medium">{a.scan_label}</span>
                        <span className="text-[10px] ml-1.5 opacity-70">
                          {a.volume_ml.toFixed(2)} ml
                          {a.change_pct != null && (
                            <> ({a.change_pct > 0 ? "+" : ""}{a.change_pct}%)</>
                          )}
                        </span>
                      </div>
                      <span className="font-bold text-[11px]">{a.rano_response}</span>
                    </div>
                  ))}
                </div>
              )}

              {/* 타임라인 목록 */}
              <div className="space-y-1">
                {timeline.map((entry, i) => (
                  <div key={i} className="flex items-center gap-2 text-xs text-gray-400 bg-gray-800/40 rounded px-2 py-1">
                    <span className="text-[10px] font-mono text-gray-600 w-4">{i + 1}</span>
                    <span className="text-gray-300 font-medium">{entry.scan_label}</span>
                    <span className="ml-auto font-mono">{entry.volume_ml.toFixed(2)} ml</span>
                    {entry.scan_date && (
                      <span className="text-[10px] text-gray-600">{entry.scan_date.slice(0, 10)}</span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {timeline && timeline.length === 0 && (
            <p className="text-xs text-gray-500 text-center py-1">
              이 환자 ID로 등록된 다른 스캔이 없습니다.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
