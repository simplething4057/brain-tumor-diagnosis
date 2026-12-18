import RadiogenomicsPanel from "./RadiogenomicsPanel";
import TrialMatchingPanel from "./TrialMatchingPanel";
import MDTPanel from "./MDTPanel";
import LongitudinalPanel from "./LongitudinalPanel";
import ReportPanel from "./ReportPanel";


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

export default function ResultPanel({ result, recordId }) {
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
          <ReportPanel recordId={recordId} />
          <RadiogenomicsPanel recordId={recordId} />
          <TrialMatchingPanel recordId={recordId} />
          <MDTPanel recordId={recordId} />
          <LongitudinalPanel recordId={recordId} />
        </div>
      )}

    </div>
  );
}
