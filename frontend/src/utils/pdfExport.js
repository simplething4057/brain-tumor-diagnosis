/**
 * MDT / 방사선 보고서 PDF 출력 유틸리티
 * 브라우저 네이티브 print-to-PDF 사용 (한국어 폰트 완벽 지원, 외부 라이브러리 없음)
 */

// ── CSS ───────────────────────────────────────────────────────────────────────

const PRINT_CSS = `
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', '맑은 고딕', 'Noto Sans KR', sans-serif;
  font-size: 10.5pt;
  line-height: 1.7;
  color: #111;
  background: #fff;
}
.page { max-width: 760px; margin: 0 auto; padding: 20mm 18mm; }
.report-header { margin-bottom: 20px; }
.report-title {
  font-size: 17pt;
  font-weight: 700;
  color: #1a1a6e;
  border-bottom: 2.5px solid #1a1a6e;
  padding-bottom: 10px;
  margin-bottom: 8px;
}
.report-meta { font-size: 9pt; color: #555; }
h2 {
  font-size: 12.5pt;
  font-weight: 700;
  color: #2c2c8a;
  border-left: 4px solid #4f46e5;
  padding-left: 10px;
  margin: 22px 0 10px;
}
h3 { font-size: 11pt; color: #333; margin: 16px 0 6px; }
p { margin-bottom: 5px; }
strong { font-weight: 700; }
hr { border: none; border-top: 1px solid #ddd; margin: 18px 0; }
.section-block {
  border: 1px solid #c9d6f0;
  border-radius: 5px;
  padding: 12px 15px;
  margin-bottom: 12px;
  background: #f8faff;
  page-break-inside: avoid;
}
.section-label {
  font-size: 10pt;
  font-weight: 700;
  color: #4f46e5;
  margin-bottom: 8px;
  padding-bottom: 6px;
  border-bottom: 1px solid #c9d6f0;
}
.section-label .icon { margin-right: 4px; }
.synthesis-block {
  border: 1.5px solid #4f46e5;
  border-radius: 5px;
  padding: 14px 16px;
  background: #f4f4ff;
  page-break-inside: avoid;
  margin-top: 4px;
}
.radiology-block {
  border: 1px solid #94a3b8;
  border-radius: 5px;
  padding: 12px 15px;
  margin-bottom: 14px;
  background: #f8f9fb;
}
.disclaimer {
  font-size: 8.5pt;
  color: #888;
  border-top: 1px solid #ddd;
  padding-top: 10px;
  margin-top: 28px;
  text-align: center;
}
@media print {
  body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .page { padding: 0; }
  @page { margin: 20mm 15mm; size: A4 portrait; }
  .section-block, .synthesis-block, .radiology-block { page-break-inside: avoid; }
}
`;

// ── 마크다운 → HTML 변환 ──────────────────────────────────────────────────────

function mdToHtml(text) {
  if (!text) return '';
  return text
    // 코드블록 보호 (변환 전 임시 치환 불필요 — 보고서에 코드블록 없음)
    .replace(/^#{3}\s+(.*)/gm, '<h3>$1</h3>')
    .replace(/^#{2}\s+(.*)/gm, '<h2>$1</h2>')
    .replace(/^#{1}\s+(.*)/gm, '<h1>$1</h1>')
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/`(.*?)`/g, '<code>$1</code>')
    .replace(/^---$/gm, '<hr>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br>')
    .replace(/^/, '<p>')
    .replace(/$/, '</p>')
    // h 태그 주변 p 정리
    .replace(/<p>(<h[1-3]>)/g, '$1')
    .replace(/(<\/h[1-3]>)<\/p>/g, '$1')
    .replace(/<p>(<hr>)<\/p>/g, '$1')
    .replace(/<p><\/p>/g, '');
}

// ── 섹션 추출 (mdt_report 텍스트에서 전공별 2차 의견 파싱) ───────────────────

function extractSection(mdtReport, sectionTitle) {
  const escaped = sectionTitle.replace(/[[\]()⚕️🔬☢️💊]/g, (c) => `\\u${c.codePointAt(0).toString(16).padStart(4, '0')}`);
  // 더 단순한 방식: indexOf 기반 추출
  const startMarker = `### [${sectionTitle}`;
  const startIdx = mdtReport.indexOf(startMarker);
  if (startIdx === -1) return '';
  const afterHeader = mdtReport.indexOf('\n', startIdx) + 1;
  // 다음 섹션 시작 또는 --- 까지
  const nextSection = mdtReport.indexOf('\n###', afterHeader);
  const nextHr = mdtReport.indexOf('\n---', afterHeader);
  let endIdx = mdtReport.length;
  if (nextSection !== -1) endIdx = Math.min(endIdx, nextSection);
  if (nextHr !== -1) endIdx = Math.min(endIdx, nextHr);
  return mdtReport.slice(afterHeader, endIdx).trim();
}

// ── 프린트 창 열기 ────────────────────────────────────────────────────────────

function openPrintWindow(htmlContent, title) {
  const fullHtml = `<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${title}</title>
  <style>${PRINT_CSS}</style>
</head>
<body>
  <div class="page">
    ${htmlContent}
  </div>
  <script>
    window.addEventListener('load', function() {
      setTimeout(function() { window.print(); }, 400);
    });
  </script>
</body>
</html>`;

  const blob = new Blob([fullHtml], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const win = window.open(url, '_blank');
  if (!win) {
    alert('팝업이 차단되었습니다. 브라우저 주소창 옆 팝업 허용 버튼을 클릭하세요.');
    return;
  }
  // Blob URL 메모리 해제 (인쇄 완료 후)
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// ── 공용 메타 헤더 ────────────────────────────────────────────────────────────

function buildMetaHeader(title, subtitle) {
  const now = new Date().toLocaleString('ko-KR', {
    year: 'numeric', month: '2-digit', day: '2-digit',
    hour: '2-digit', minute: '2-digit',
  });
  return `
    <div class="report-header">
      <div class="report-title">${title}</div>
      ${subtitle ? `<div style="font-size:11pt;color:#333;margin-bottom:4px;">${subtitle}</div>` : ''}
      <div class="report-meta">생성 일시: ${now} &nbsp;|&nbsp; ⚠️ AI 생성 보고서 — 임상 사용 금지</div>
    </div>`;
}

// ── 공개 API ──────────────────────────────────────────────────────────────────

const SPECIALTY_ICONS = {
  radiology:          '🔬',
  neurosurgery:       '⚕️',
  radiation_oncology: '☢️',
  neuro_oncology:     '💊',
};

const SPECIALTY_LABELS = {
  radiology:          '신경방사선과',
  neurosurgery:       '신경외과',
  radiation_oncology: '방사선종양학과',
  neuro_oncology:     '신경종양내과',
};

const ROLE_ORDER = ['radiology', 'neurosurgery', 'radiation_oncology', 'neuro_oncology'];

/**
 * MDT 전체 보고서 PDF 출력
 * @param {string} mdtReport  - run_mdt()가 반환한 mdt_report 전체 텍스트
 * @param {object} opinions   - { role: round1Text }
 * @param {string} [subjectId] - 환자/검사 ID (선택)
 */
export function printFullMDTReport(mdtReport, opinions, subjectId = '') {
  let body = buildMetaHeader(
    '다학제 협진(MDT) 보고서',
    subjectId ? `검사 ID: ${subjectId}` : ''
  );

  // 1차 소견
  body += `<h2>📋 1차 소견 (전문과별)</h2>`;
  for (const role of ROLE_ORDER) {
    if (!opinions?.[role]) continue;
    const icon  = SPECIALTY_ICONS[role] ?? '👨‍⚕️';
    const label = SPECIALTY_LABELS[role] ?? role;
    body += `
    <div class="section-block">
      <div class="section-label"><span class="icon">${icon}</span>${label}</div>
      <div>${mdToHtml(opinions[role])}</div>
    </div>`;
  }

  // 2차 토론
  body += `<h2>🔄 2차 토론 (상호 검토)</h2>`;
  for (const role of ROLE_ORDER) {
    const label = SPECIALTY_LABELS[role] ?? role;
    const r2Text = extractSection(mdtReport, `${label} — 검토 의견`);
    if (!r2Text) continue;
    const icon = SPECIALTY_ICONS[role] ?? '👨‍⚕️';
    body += `
    <div class="section-block">
      <div class="section-label"><span class="icon">${icon}</span>${label} — 검토 의견</div>
      <div>${mdToHtml(r2Text)}</div>
    </div>`;
  }

  // 최종 종합
  const synthStart = mdtReport.indexOf('## ✅ 최종 종합 치료 계획');
  if (synthStart !== -1) {
    const synthEnd = mdtReport.indexOf(MDT_DISCLAIMER_MARKER, synthStart);
    const synthText = mdtReport
      .slice(mdtReport.indexOf('\n', synthStart) + 1, synthEnd !== -1 ? synthEnd : undefined)
      .trim();
    body += `<h2>✅ 최종 종합 치료 계획</h2>
<div class="synthesis-block">${mdToHtml(synthText)}</div>`;
  }

  body += `<div class="disclaimer">본 보고서는 AI가 연구 목적으로 자동 생성한 참고 자료입니다. 실제 치료 결정은 반드시 각 전문 의사의 판단에 따라야 합니다.</div>`;

  openPrintWindow(body, 'MDT 다학제 협진 보고서');
}

/**
 * 전공별 단일 PDF 출력
 * @param {string} role       - 전공 role 키
 * @param {string} round1Text - Round 1 의견 텍스트
 * @param {string} mdtReport  - 전체 mdt_report (Round 2 추출용)
 * @param {string} [subjectId]
 */
export function printSpecialtyReport(role, round1Text, mdtReport, subjectId = '') {
  const icon  = SPECIALTY_ICONS[role] ?? '👨‍⚕️';
  const label = SPECIALTY_LABELS[role] ?? role;

  let body = buildMetaHeader(
    `${icon} ${label} 소견서`,
    subjectId ? `검사 ID: ${subjectId}` : ''
  );

  // Round 1
  body += `<h2>📋 1차 소견</h2>
<div class="section-block">${mdToHtml(round1Text)}</div>`;

  // Round 2
  const r2Text = extractSection(mdtReport, `${label} — 검토 의견`);
  if (r2Text) {
    body += `<h2>🔄 2차 검토 의견 (타 전문과 소견 반영)</h2>
<div class="section-block">${mdToHtml(r2Text)}</div>`;
  }

  body += `<div class="disclaimer">본 보고서는 AI가 연구 목적으로 자동 생성한 참고 자료입니다. 실제 치료 결정은 반드시 각 전문 의사의 판단에 따라야 합니다.</div>`;

  openPrintWindow(body, `${label} 소견서`);
}

// MDT Disclaimer 시작 마커 (전체 보고서에서 Synthesis 끝 위치 탐지용)
const MDT_DISCLAIMER_MARKER = '\n\n---\n⚠️';
