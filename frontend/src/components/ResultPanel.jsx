import { useState } from "react";
import { generateReport } from "../utils/api";
import RadiogenomicsPanel from "./RadiogenomicsPanel";
import TrialMatchingPanel from "./TrialMatchingPanel";
import MDTPanel from "./MDTPanel";
import LongitudinalPanel from "./LongitudinalPanel";

const SECTION_KEYS = ["촬영 정보", "임상 증상", "MRI 소견", "결론"];

const SECTION_STYLE = {
  "촬영 정보": { icon: "🔬", color: "text-sky-400",    border: "border-sky-700"    },
  "임상 증상": { icon: "🩺", color: "text-yellow-400", border: "border-yellow-700" },
  "MRI 소견": { icon: "🧠", color: "text-indigo-400",  border: "border-indigo-700" },
  "결론":     { icon: "📌", color: "text-green-400",   border: "border-green-700"  },
};

function parseReport(text) {
  // Split on **[섹션명]** headers (with optional surrounding whitespace/newlines)
  const headerRe = /\*{0,2}\[?(촬영 정보|임상 증상|MRI 소견|결론)\]?\*{0,2}/g;
  const sections = [];
  let lastKey = null;
  let lastIndex = 0;

  for (const m of text.matchAll(headerRe)) {
    if (lastKey !== null) {
      sections.push({ key: lastKey, body: text.slice(lastIndex, m.index).trim() });
    }
    lastKey = m[1];
    lastIndex = m.index + m[0].length;
  }
  if (lastKey !== null) {
    sections.push({ key: lastKey, body: text.slice(lastIndex).trim() });
  }

  // Fallback: return raw text if no sections found
  if (sections.length === 0) {
    return [{ key: null, body: text.trim() }];
  }
  return sections;
}

function ReportSection({ sectionKey, body }) {
  const style = SECTION_STYLE[sectionKey];

  const lines = body.split("\n").filter(l => l.trim() !== "");
  const isBullet = lines.some(l => /^[\*\-]\s/.test(l.trim()));

  return (
    <div className={`border-l-2 pl-3 py-0.5 ${style?.border ?? "border-gray-600"}`}>
      <p className={`text-[10px] font-bold uppercase tracking-widest mb-1 ${style?.color ?? "text-gray-400"}`}>
        {style?.icon ?? ""} {sectionKey}
      </p>
      {isBullet ? (
        <ul className="space-y-0.5">
          {lines.map((l, i) => {
            const cleaned = l.replace(/^[\*\-]\s+/, "").replace(/\*\*(.*?)\*\*/g, "$1");
            return (
              <li key={i} className="flex gap-1.5 text-xs text-gray-300 leading-relaxed">
                <span className={`mt-0.5 shrink-0 ${style?.color ?? "text-gray-400"}`}>•</span>
                <span>{cleaned}</span>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="text-xs text-gray-300 leading-relaxed">
          {body.replace(/\*\*(.*?)\*\*/g, "$1")}
        </p>
      )}
    </div>
  );
}

const LABEL_INFO = {
  GLI: {
    name: "Glioma",
    name_ko: "신경교종",
    color: "text-yellow-400",
    bg: "bg-yellow-400",
    desc: "IDH 변이 여부 및 분자 마커 확인 권고",
  },
  MEN: {
    name: "Meningioma",
    name_ko: "수막종",
    color: "text-green-400",
    bg: "bg-green-400",
    desc: "경막 기반 외부 종양 — 수술적 접근 고려",
  },
  MET: {
    name: "Metastasis",
    name_ko: "전이성 종양",
    color: "text-red-400",
    bg: "bg-red-400",
    desc: "원발성 악성종양 병력 확인 및 전신 검사 권고",
  },
};

function ProbBar({ label, prob, isMax }) {
  const info = LABEL_INFO[label];
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs">
        <span className={isMax ? info.color + " font-bold" : "text-gray-400"}>
          {label} — {info.name_ko}
        </span>
        <span className={isMax ? info.color + " font-bold" : "text-gray-400"}>
          {(prob * 100).toFixed(1)}%
        </span>
      </div>
      <div className="h-2 rounded-full bg-gray-700">
        <div
          className={`h-2 rounded-full transition-all duration-500 ${info.bg}`}
          style={{ width: `${prob * 100}%` }}
        />
      </div>
    </div>
  );
}

const MODE_BADGE = {
  segresnet:   { label: "SegResNet",    cls: "bg-indigo-900 text-indigo-300 border-indigo-700" },
  brats_docker:{ label: "BraTS Docker", cls: "bg-purple-900 text-purple-300 border-purple-700" },
  seg:         { label: "Seg 직접 업로드", cls: "bg-gray-700 text-gray-300 border-gray-600" },
};

// ── 불확실성 배지 ──────────────────────────────────────────────────────────
function ConfidenceBadge({ confidence }) {
  const pct = confidence * 100;
  if (pct >= 85) return (
    <span className="text-[10px] px-2 py-0.5 rounded border bg-green-900/40 text-green-300 border-green-700">
      고신뢰 ≥85%
    </span>
  );
  if (pct >= 70) return (
    <span className="text-[10px] px-2 py-0.5 rounded border bg-yellow-900/40 text-yellow-300 border-yellow-700">
      보통 70–85%
    </span>
  );
  if (pct >= 50) return (
    <span className="text-[10px] px-2 py-0.5 rounded border bg-orange-900/40 text-orange-300 border-orange-700">
      ⚠ 불확실 50–70%
    </span>
  );
  return (
    <span className="text-[10px] px-2 py-0.5 rounded border bg-red-900/40 text-red-300 border-red-700">
      ⛔ 매우 불확실 &lt;50%
    </span>
  );
}

function UncertaintyWarning({ confidence }) {
  const pct = confidence * 100;
  if (pct >= 70) return null;
  return (
    <div className={`mt-2 rounded px-3 py-2 text-xs border ${
      pct >= 50
        ? "bg-orange-900/20 border-orange-700/60 text-orange-300"
        : "bg-red-900/20 border-red-700/60 text-red-300"
    }`}>
      {pct >= 50
        ? "⚠ 신뢰도가 낮습니다. 세그멘테이션 마스크 품질을 확인하고 전문의 판단을 우선하세요."
        : "⛔ 신뢰도가 매우 낮습니다. 이 결과를 단독으로 사용하지 마세요. MRI 파일 품질 또는 업로드 모달리티를 재확인하세요."}
    </div>
  );
}

// ── 정량 지표 대시보드 ─────────────────────────────────────────────────────
const METRICS_CONFIG = {
  GLI: {
    volume_key: "gli_total_volume_mm3",
    lesion_key: "gli_lesion_count",
    ratios: [
      { key: "gli_et_ratio",    label: "ET (조영증강 종양)", color: "#ffee00" },
      { key: "gli_edema_ratio", label: "ED (주변 부종)",     color: "#cc6600" },
      { key: "gli_core_ratio",  label: "NCR (괴사 핵심부)",  color: "#992200" },
    ],
  },
  MEN: {
    volume_key: "men_total_volume_mm3",
    lesion_key: "men_lesion_count",
    ratios: [
      { key: "men_et_ratio",    label: "ET (조영증강 종양)", color: "#992200" },
      { key: "men_core_ratio",  label: "NE-T (비조영증강)",  color: "#cc6600" },
      { key: "men_edema_ratio", label: "SNFH (부종/침윤)",   color: "#ffee00" },
    ],
  },
  MET: {
    volume_key: "met_total_volume_mm3",
    lesion_key: "met_lesion_count",
    ratios: [
      { key: "met_core_ratio",  label: "NETC (괴사+낭포)",   color: "#992200" },
      { key: "met_edema_ratio", label: "SNFH (부종/침윤)",   color: "#cc6600" },
      { key: "met_et_ratio",    label: "ET (조영증강 종양)", color: "#ffee00" },
    ],
  },
};

function MetricsDashboard({ prediction, features }) {
  if (!features || Object.keys(features).length === 0) return null;
  const cfg = METRICS_CONFIG[prediction];
  if (!cfg) return null;

  const volumeMl = ((features[cfg.volume_key] || 0) / 1000).toFixed(2);
  const lesionCount = features[cfg.lesion_key] ?? "—";

  return (
    <div className="rounded-lg bg-gray-800 border border-gray-700 p-3 space-y-3">
      <p className="text-xs text-gray-400 uppercase tracking-wider">종양 정량 지표</p>

      {/* 부피 · 병변 수 */}
      <div className="flex gap-3">
        <div className="flex-1 bg-gray-700/50 rounded p-2 text-center">
          <p className="text-[10px] text-gray-500 mb-0.5">전체 부피</p>
          <p className="text-sm font-bold text-white">{volumeMl} <span className="text-xs font-normal text-gray-400">ml</span></p>
        </div>
        <div className="flex-1 bg-gray-700/50 rounded p-2 text-center">
          <p className="text-[10px] text-gray-500 mb-0.5">병변 수</p>
          <p className="text-sm font-bold text-white">{lesionCount} <span className="text-xs font-normal text-gray-400">개</span></p>
        </div>
      </div>

      {/* 조직 비율 바 */}
      <div className="space-y-1.5">
        {cfg.ratios.map(({ key, label, color }) => {
          const ratio = features[key] ?? 0;
          const pct = (ratio * 100).toFixed(1);
          return (
            <div key={key}>
              <div className="flex justify-between text-[10px] text-gray-400 mb-0.5">
                <span className="flex items-center gap-1">
                  <span className="inline-block w-2 h-2 rounded-sm" style={{ background: color }} />
                  {label}
                </span>
                <span>{pct}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-gray-700">
                <div
                  className="h-1.5 rounded-full transition-all duration-500"
                  style={{ width: `${pct}%`, background: color }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <p className="text-[10px] text-gray-600">※ 비율은 전체 종양 복셀 대비 각 조직 비중</p>
    </div>
  );
}

export default function ResultPanel({ result, recordId, captureViewerImage }) {
  const [report, setReport] = useState(null);
  const [loadingReport, setLoadingReport] = useState(false);
  const [reportError, setReportError] = useState(null);

  if (!result) return null;

  const { prediction, confidence, probabilities, features, mode } = result;

  if (prediction === "PENDING") {
    return (
      <div className="space-y-4">
        <div className="rounded-lg p-4 border border-yellow-600 border-opacity-50 bg-yellow-900 bg-opacity-20">
          <p className="text-xs text-yellow-400 uppercase tracking-wider mb-1">상태</p>
          <h3 className="text-lg font-bold text-yellow-300">영상 업로드 완료</h3>
          <p className="text-sm text-gray-400 mt-1">MRI 파일이 서버에 저장되었습니다.</p>
        </div>
        <div className="rounded-lg p-4 bg-gray-800 border border-gray-700 text-xs text-gray-400 space-y-2">
          <p className="font-semibold text-gray-300">처리 중인 단계</p>
          <ol className="list-decimal list-inside space-y-1">
            <li>MRI 전처리 (Orientation · Spacing 정규화)</li>
            <li>SegResNet 추론 → BraTS 세그멘테이션 생성</li>
            <li>피처 추출 → RandomForest 종양 유형 분류</li>
          </ol>
          <p className="text-indigo-400 mt-2">
            SegResNet 추론 중 — 완료 후 결과가 자동으로 표시됩니다.
          </p>
        </div>
      </div>
    );
  }

  const info = LABEL_INFO[prediction];

  const handleExportPDF = () => {
    // NiiVueViewer ref에서 drawScene() → toDataURL() 순서로 캡처
    const mriDataUrl = captureViewerImage ? captureViewerImage() : "";

    const reportHtml = (report || "")
      .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
      .replace(/\*(.*?)\*/g, "<em>$1</em>")
      .replace(/\n/g, "<br/>");

    const printContent = `<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8"/>
  <title>뇌종양 방사선 판독 보고서</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; color: #111; font-size: 13px; line-height: 1.7; }

    .page { width: 100%; min-height: 100vh; page-break-after: always; }
    .page:last-child { page-break-after: auto; }

    /* 1페이지: MRI 영상 */
    .page-mri {
      background: #0c0c14;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 40px;
      gap: 20px;
    }
    .page-mri .title { color: #e2e8f0; font-size: 17px; font-weight: bold; }
    .page-mri img { max-width: 100%; max-height: 72vh; object-fit: contain; border: 1px solid #2d3748; border-radius: 8px; }
    .page-mri .no-img { color: #4a5568; font-size: 14px; border: 2px dashed #2d3748; padding: 60px 80px; border-radius: 8px; text-align: center; }
    .page-mri .badge-row { display: flex; align-items: center; gap: 12px; color: #a0aec0; font-size: 12px; flex-wrap: wrap; justify-content: center; }

    /* 2페이지: 보고서 */
    .page-report { padding: 48px; background: #fff; }
    .page-report h1 { font-size: 18px; border-bottom: 2px solid #2d3748; padding-bottom: 8px; margin-bottom: 16px; }
    .page-report .meta { color: #555; font-size: 12px; margin-bottom: 24px; padding-bottom: 12px; border-bottom: 1px solid #e2e8f0; }
    .report-body { color: #1a202c; font-size: 13px; }

    .badge { display: inline-block; padding: 3px 12px; border-radius: 4px; background: #1a1a2e; color: #fff; font-weight: bold; font-size: 13px; margin-right: 6px; }
    strong { font-weight: 700; }
    em { font-style: italic; }

    @media print { .page { min-height: 100vh; } }
  </style>
</head>
<body>

  <!-- 1페이지: MRI 영상 -->
  <div class="page page-mri">
    <div class="title">🧠 뇌 MRI 영상</div>
    ${mriDataUrl
      ? `<img src="${mriDataUrl}" alt="MRI 영상" />`
      : `<div class="no-img">MRI 영상을 캡처할 수 없습니다.<br/>뷰어에서 직접 확인하세요.</div>`
    }
    <div class="badge-row">
      <span class="badge">${prediction}</span>
      <span>${info.name} — ${info.name_ko}</span>
      <span>신뢰도 ${(confidence * 100).toFixed(1)}%</span>
      <span>GLI ${(probabilities.GLI * 100).toFixed(1)}% / MEN ${(probabilities.MEN * 100).toFixed(1)}% / MET ${(probabilities.MET * 100).toFixed(1)}%</span>
    </div>
  </div>

  <!-- 2페이지: 판독 보고서 -->
  <div class="page page-report">
    <h1>🧠 뇌종양 방사선 판독 보고서</h1>
    <div class="meta">
      <span class="badge">${prediction}</span>
      신뢰도: ${(confidence * 100).toFixed(1)}%
      &nbsp;|&nbsp; GLI ${(probabilities.GLI * 100).toFixed(1)}% / MEN ${(probabilities.MEN * 100).toFixed(1)}% / MET ${(probabilities.MET * 100).toFixed(1)}%
    </div>
    <div class="report-body">${reportHtml}</div>
  </div>

  <script>window.onload = function(){ window.print(); }<\/script>
</body>
</html>`;

    const blob = new Blob([printContent], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const win = window.open(url, "_blank");
    if (win) win.focus();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  };

  const handleGenerateReport = async () => {
    setLoadingReport(true);
    setReportError(null);
    try {
      const text = await generateReport(recordId);
      setReport(text);
    } catch (e) {
      setReportError("보고서 생성 실패: " + e.message);
    } finally {
      setLoadingReport(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* 예측 결과 헤더 */}
      <div className={`rounded-lg p-4 border border-opacity-30 bg-opacity-10 ${info.bg} border-current`}>
        <div className="flex items-start justify-between">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <p className="text-xs text-gray-400 uppercase tracking-wider">예측 결과</p>
              {mode && MODE_BADGE[mode] && (
                <span className={`text-[10px] px-1.5 py-0.5 rounded border font-mono ${MODE_BADGE[mode].cls}`}>
                  {MODE_BADGE[mode].label}
                </span>
              )}
            </div>
            <h3 className={`text-2xl font-bold ${info.color}`}>{prediction}</h3>
            <p className="text-sm text-gray-300">{info.name} — {info.name_ko}</p>
          </div>
          <div className="text-right">
            <p className="text-xs text-gray-400">신뢰도</p>
            <p className={`text-xl font-bold ${info.color}`}>
              {(confidence * 100).toFixed(1)}%
            </p>
            <ConfidenceBadge confidence={confidence} />
          </div>
        </div>
        <p className="text-xs text-gray-400 mt-2 border-t border-gray-700 pt-2">
          {info.desc}
        </p>
        <UncertaintyWarning confidence={confidence} />
      </div>

      {/* 확률 바 */}
      <div className="space-y-2">
        <p className="text-xs text-gray-400 uppercase tracking-wider">분류 확률</p>
        {Object.entries(probabilities)
          .sort(([, a], [, b]) => b - a)
          .map(([label, prob]) => (
            <ProbBar
              key={label}
              label={label}
              prob={prob}
              isMax={label === prediction}
            />
          ))}
      </div>

      {/* 정량 지표 대시보드 */}
      <MetricsDashboard prediction={prediction} features={features} />

      {/* ── 고급 분석 패널 ─────────────────────────────────────────────── */}
      {recordId && (
        <div className="space-y-2 pt-1">
          <p className="text-[10px] text-gray-500 uppercase tracking-wider">고급 분석</p>
          <RadiogenomicsPanel recordId={recordId} />
          <TrialMatchingPanel recordId={recordId} />
          <MDTPanel recordId={recordId} />
          <LongitudinalPanel recordId={recordId} />
        </div>
      )}

      {/* RAG 보고서 섹션 */}
      <div>
        {!report ? (
          <button
            onClick={handleGenerateReport}
            disabled={loadingReport}
            className={`w-full py-2 rounded-lg text-sm font-medium transition border ${
              loadingReport
                ? "border-gray-600 text-gray-500 cursor-not-allowed"
                : "border-indigo-500 text-indigo-400 hover:bg-indigo-500 hover:text-white"
            }`}
          >
            {loadingReport ? (
              <span className="flex items-center justify-center gap-2">
                <span className="animate-spin w-4 h-4 border-2 border-indigo-400 border-t-transparent rounded-full" />
                보고서 생성 중 (LLM)...
              </span>
            ) : (
              "📋 방사선 소견 보고서 생성 (RAG + LLM)"
            )}
          </button>
        ) : (
          <div className="rounded-lg bg-gray-800 border border-gray-600 p-4">
            <div className="flex items-center justify-between mb-3">
              <h4 className="text-sm font-semibold text-indigo-300">
                📋 방사선 소견 보고서
              </h4>
              <div className="flex items-center gap-2">
                <button
                  onClick={handleExportPDF}
                  className="text-xs text-indigo-400 hover:text-indigo-200 border border-indigo-700 rounded px-2 py-0.5 transition"
                >
                  PDF 저장
                </button>
                <button
                  onClick={() => setReport(null)}
                  className="text-xs text-gray-500 hover:text-gray-300"
                >
                  닫기
                </button>
              </div>
            </div>
            <div className="space-y-3">
              {parseReport(report).map((sec, i) =>
                sec.key ? (
                  <ReportSection key={i} sectionKey={sec.key} body={sec.body} />
                ) : (
                  <p key={i} className="text-xs text-gray-300 leading-relaxed whitespace-pre-wrap">
                    {sec.body}
                  </p>
                )
              )}
            </div>
          </div>
        )}
        {reportError && (
          <p className="text-xs text-red-400 mt-2">{reportError}</p>
        )}
      </div>
    </div>
  );
}
