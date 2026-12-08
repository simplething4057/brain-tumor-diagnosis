import { useEffect, useRef, useState, forwardRef, useImperativeHandle } from "react";
import { Niivue } from "@niivue/niivue";
import { getFileUrl } from "../utils/api";

const SEG_LABELS = {
  GLI: [
    { label: "NCR (괴사 핵심부)",   color: "#992200" },
    { label: "ED (주변 부종)",       color: "#cc6600" },
    { label: "ET (조영증강 종양)",   color: "#ffee00" },
  ],
  MEN: [
    { label: "ET (조영증강 종양)",   color: "#992200" },
    { label: "NE-T (비조영증강)",    color: "#cc6600" },
    { label: "SNFH (부종/침윤)",     color: "#ffee00" },
  ],
  MET: [
    { label: "NETC (괴사+낭포)",     color: "#992200" },
    { label: "SNFH (부종/침윤)",     color: "#cc6600" },
    { label: "ET (조영증강 종양)",   color: "#ffee00" },
  ],
};

const NiiVueViewer = forwardRef(function NiiVueViewer(
  { subjectId, availableModalities, fileExts = {}, prediction = null },
  ref
) {
  const canvasRef = useRef(null);
  const nvRef = useRef(null);
  const [activeModality, setActiveModality] = useState(
    availableModalities.includes("t1c") ? "t1c" : availableModalities[0]
  );
  const [showSeg, setShowSeg] = useState(true);

  // subjectId가 바뀌면 activeModality를 새 모달리티 목록에 맞게 리셋
  useEffect(() => {
    const defaultMod = availableModalities.includes("t1c")
      ? "t1c"
      : availableModalities[0];
    setActiveModality(defaultMod);
  }, [subjectId]);
  const [sliceType, setSliceType] = useState(2);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  // 부모(App)에서 captureImage()를 호출할 수 있도록 노출
  useImperativeHandle(ref, () => ({
    captureImage() {
      const nv = nvRef.current;
      const canvas = canvasRef.current;
      if (!nv || !canvas) return "";
      try {
        // drawScene()으로 프레임버퍼를 채운 직후 toDataURL() 호출
        nv.drawScene();
        return canvas.toDataURL("image/png");
      } catch (e) {
        console.warn("MRI 캡처 실패:", e);
        return "";
      }
    },
  }));

  useEffect(() => {
    if (!canvasRef.current || !subjectId) return;

    // NiiVue는 preserveDrawingBuffer: false로 WebGL 컨텍스트를 생성해
    // toDataURL()이 빈 이미지를 반환합니다.
    // NiiVue 초기화 전에 이 캔버스의 getContext만 패치해 true로 강제합니다.
    const canvas = canvasRef.current;
    const _origGetContext = canvas.getContext.bind(canvas);
    canvas.getContext = (type, attrs) =>
      _origGetContext(type, { ...attrs, preserveDrawingBuffer: true });

    const nv = new Niivue({
      show3Dcrosshair: true,
      backColor: [0.07, 0.07, 0.1, 1],
      crosshairColor: [1, 0, 0, 0.8],
      selectionBoxColor: [1, 1, 1, 0.5],
      isColorbar: false,
    });

    // 패치 복원 (다른 컨텍스트에 영향 없도록)
    canvas.getContext = _origGetContext;

    nv.attachToCanvas(canvasRef.current);
    nvRef.current = nv;

    loadVolumes(nv, subjectId, activeModality, showSeg, fileExts);

    return () => {};
  }, [subjectId]);

  const loadVolumes = async (nv, sid, modality, withSeg, exts = {}) => {
    setIsLoading(true);
    setError(null);
    try {
      const volumes = [];
      const isSegOnly = modality === "seg";

      if (!isSegOnly) {
        const modExt = exts[modality] || ".nii";
        volumes.push({
          url: getFileUrl(sid, modality),
          name: `${modality}${modExt}`,
          colormap: "gray",
          opacity: 1.0,
          visible: true,
        });
      }

      if (withSeg && availableModalities.includes("seg")) {
        const segExt = exts["seg"] || ".nii";
        volumes.push({
          url: getFileUrl(sid, "seg"),
          name: `seg${segExt}`,
          colormap: "brats_seg",
          opacity: isSegOnly ? 1.0 : 0.8,
          visible: true,
        });
      }

      // BraTS 레이블 discrete 컬러맵 등록
      // label 0=배경(투명), 1=NCR #992200, 2=ED #cc6600, 3=ET #ffee00
      // cal_min=0.5, cal_max=4.0 → label 1→14%, 2→43%, 3→71% of LUT
      const lut = { R: [], G: [], B: [], A: [] };
      for (let i = 0; i < 256; i++) {
        const t = i / 255;
        let r = 0, g = 0, b = 0, a = 0;
        if (t >= 0.07 && t < 0.28) {
          r = 153; g = 34; b = 0; a = 255;   // NCR #992200
        } else if (t >= 0.28 && t < 0.57) {
          r = 204; g = 102; b = 0; a = 255;  // ED #cc6600
        } else if (t >= 0.57) {
          r = 255; g = 238; b = 0; a = 255;  // ET #ffee00
        }
        lut.R.push(r); lut.G.push(g); lut.B.push(b); lut.A.push(a);
      }
      nv.addColormap("brats_seg", lut);

      await nv.loadVolumes(volumes);

      const segVolIdx = nv.volumes.length - 1;
      if (nv.volumes.length > 0 && availableModalities.includes("seg")) {
        const segVol = nv.volumes[segVolIdx];
        segVol.cal_min = 0.5;
        segVol.cal_max = 4.0;
        nv.updateGLVolume();
      }

      nv.setSliceType(sliceType);
    } catch (e) {
      setError(`NiiVue 로드 실패: ${e.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  const handleModalityChange = async (mod) => {
    setActiveModality(mod);
    if (nvRef.current && subjectId) {
      await loadVolumes(nvRef.current, subjectId, mod, showSeg, fileExts);
    }
  };

  const handleToggleSeg = async () => {
    const next = !showSeg;
    setShowSeg(next);
    if (nvRef.current && subjectId) {
      await loadVolumes(nvRef.current, subjectId, activeModality, next, fileExts);
    }
  };

  const handleSliceType = (type) => {
    setSliceType(type);
    if (nvRef.current) nvRef.current.setSliceType(type);
  };

  return (
    <div className="flex flex-col h-full bg-gray-900 rounded-lg overflow-hidden border border-gray-700">
      {/* 뷰어 툴바 */}
      <div className="flex items-center gap-2 px-3 py-2 bg-gray-800 border-b border-gray-700 flex-wrap">
        <span className="text-xs text-gray-400 mr-1">모달리티:</span>
        {availableModalities
          .filter((m) => m !== "seg")
          .map((mod) => (
            <button
              key={mod}
              onClick={() => handleModalityChange(mod)}
              className={`px-2 py-1 rounded text-xs font-mono uppercase transition ${
                activeModality === mod
                  ? "bg-brand-500 text-white"
                  : "bg-gray-700 text-gray-300 hover:bg-gray-600"
              }`}
            >
              {mod}
            </button>
          ))}

        <div className="w-px h-4 bg-gray-600 mx-1" />

        <button
          onClick={handleToggleSeg}
          className={`px-2 py-1 rounded text-xs transition ${
            showSeg
              ? "bg-orange-600 text-white"
              : "bg-gray-700 text-gray-400 hover:bg-gray-600"
          }`}
        >
          {showSeg ? "SEG ON" : "SEG OFF"}
        </button>

        <div className="w-px h-4 bg-gray-600 mx-1" />

        <span className="text-xs text-gray-400">뷰:</span>
        {[
          { label: "Axial", val: 0 },
          { label: "Multi", val: 2 },
          { label: "3D", val: 3 },
        ].map(({ label, val }) => (
          <button
            key={val}
            onClick={() => handleSliceType(val)}
            className={`px-2 py-1 rounded text-xs transition ${
              sliceType === val
                ? "bg-indigo-600 text-white"
                : "bg-gray-700 text-gray-300 hover:bg-gray-600"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* 색상 범례 */}
      {showSeg && availableModalities.includes("seg") && (
        <div className="flex flex-col px-3 py-1.5 bg-gray-800 border-b border-gray-700 text-xs text-gray-400 gap-1">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="font-medium text-gray-300 shrink-0">
              SEG 범례{prediction ? ` (${prediction})` : ""}:
            </span>
            {(SEG_LABELS[prediction] ?? SEG_LABELS.GLI).map(({ label, color }) => (
              <span key={label} className="flex items-center gap-1">
                <span
                  className="inline-block w-3 h-3 rounded-sm border border-gray-600"
                  style={{ background: color }}
                />
                {label}
              </span>
            ))}
          </div>
          <span className="text-gray-500 text-[10px]">
            {prediction
              ? `※ 예측 결과 ${prediction}에 맞는 레이블이 표시됩니다. BraTS 종양 타입마다 같은 번호가 다른 조직을 의미합니다.`
              : "※ 예측 완료 후 종양 타입(GLI·MEN·MET)에 따라 레이블이 자동으로 변경됩니다."}
          </span>
        </div>
      )}

      {/* 캔버스 */}
      <div className="relative flex-1 min-h-0">
        {isLoading && (
          <div className="absolute inset-0 flex items-center justify-center bg-gray-900 bg-opacity-80 z-10">
            <div className="text-center">
              <div className="animate-spin w-8 h-8 border-4 border-brand-500 border-t-transparent rounded-full mx-auto mb-2" />
              <p className="text-sm text-gray-300">MRI 로딩 중...</p>
            </div>
          </div>
        )}
        {error && (
          <div className="absolute inset-0 flex items-center justify-center">
            <p className="text-red-400 text-sm">{error}</p>
          </div>
        )}
        <canvas
          ref={canvasRef}
          className="w-full h-full"
          style={{ touchAction: "none" }}
        />
      </div>
    </div>
  );
});

export default NiiVueViewer;
