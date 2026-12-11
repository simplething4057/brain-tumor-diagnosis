import { useState, useCallback } from "react";
import { useDropzone } from "react-dropzone";

const MODALITIES = [
  { key: "t1c", label: "T1C", required: false },
  { key: "t1n", label: "T1N", required: false },
  { key: "t2f", label: "T2F / FLAIR", required: false },
  { key: "t2w", label: "T2W", required: false },
  { key: "seg", label: "Segmentation", required: false, isOrange: true },
];

function ModalityDropzone({ modality, file, onFile, isDicomMode }) {
  const { label, isOrange } = modality;
  const hint = isDicomMode ? ".zip (DICOM 시리즈)" : ".nii / .nii.gz";

  const onDrop = useCallback(
    (accepted) => {
      if (accepted.length > 0) onFile(modality.key, accepted[0]);
    },
    [modality.key, onFile]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    multiple: false,
  });

  return (
    <div
      {...getRootProps()}
      className={`border-2 border-dashed rounded-lg p-3 cursor-pointer transition text-center ${
        isDragActive
          ? "border-brand-500 bg-brand-500 bg-opacity-10"
          : file
          ? "border-green-500 bg-green-500 bg-opacity-10"
          : isOrange
          ? "border-orange-500 border-opacity-60 hover:border-orange-400"
          : "border-gray-600 hover:border-gray-500"
      }`}
    >
      <input {...getInputProps()} />
      <span className={`text-xs font-semibold uppercase ${isOrange ? "text-orange-400" : "text-blue-400"}`}>
        {label}
      </span>
      {file ? (
        <p className="text-xs text-green-400 mt-1 truncate">{file.name}</p>
      ) : (
        <p className="text-xs text-gray-500 mt-1">
          {isDragActive ? "놓으세요" : hint}
        </p>
      )}
    </div>
  );
}

export default function FileUploader({ onPredict, isLoading }) {
  const [files, setFiles] = useState({});
  const [isDicomMode, setIsDicomMode] = useState(false);

  const handleFile = useCallback((key, file) => {
    setFiles((prev) => ({ ...prev, [key]: file }));
  }, []);

  const handleModeToggle = (dicom) => {
    setIsDicomMode(dicom);
    setFiles({});
  };

  const hasMRI = ["t1c", "t1n", "t2f", "t2w"].some((k) => !!files[k]);

  const handleSubmit = () => {
    if (!files.seg && !hasMRI) {
      alert("seg 또는 MRI 파일(T1C/T1N/T2F/T2W) 중 최소 1개를 업로드해 주세요.");
      return;
    }
    onPredict(files);
  };

  const canSubmit = (!!files.seg || hasMRI) && !isLoading;

  return (
    <div className="space-y-3">
      <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
        MRI 파일 업로드
      </h2>

      {/* 업로드 모드 토글 */}
      <div className="flex rounded-lg overflow-hidden border border-gray-700 text-xs">
        <button
          onClick={() => handleModeToggle(false)}
          className={`flex-1 py-1.5 transition font-medium ${
            !isDicomMode ? "bg-brand-500 text-white" : "bg-gray-800 text-gray-400 hover:text-gray-200"
          }`}
        >
          NIfTI
        </button>
        <button
          onClick={() => handleModeToggle(true)}
          className={`flex-1 py-1.5 transition font-medium ${
            isDicomMode ? "bg-brand-500 text-white" : "bg-gray-800 text-gray-400 hover:text-gray-200"
          }`}
        >
          DICOM (zip)
        </button>
      </div>

      {isDicomMode && (
        <p className="text-[10px] text-cyan-400 bg-cyan-900/20 border border-cyan-800 rounded px-2 py-1.5">
          각 모달리티별 DICOM 시리즈를 개별 .zip으로 압축하여 업로드하세요.
        </p>
      )}

      <div className="grid grid-cols-1 gap-2">
        {MODALITIES.map((mod) => (
          <ModalityDropzone
            key={mod.key}
            modality={mod}
            file={files[mod.key]}
            onFile={handleFile}
            isDicomMode={isDicomMode}
          />
        ))}
      </div>

      <button
        onClick={handleSubmit}
        disabled={!canSubmit}
        className={`w-full py-2.5 rounded-lg text-sm font-semibold transition ${
          canSubmit
            ? "bg-brand-500 hover:bg-brand-600 text-white"
            : "bg-gray-700 text-gray-500 cursor-not-allowed"
        }`}
      >
        {isLoading ? (
          <span className="flex items-center justify-center gap-2">
            <span className="animate-spin w-4 h-4 border-2 border-white border-t-transparent rounded-full" />
            분석 중...
          </span>
        ) : (
          "🔬 분류 시작"
        )}
      </button>

      <p className="text-xs text-gray-500 text-center">
        {isDicomMode
          ? "모달리티별 DICOM .zip — 최소 1개 필요"
          : "MRI(t1c/t1n/t2f/t2w) 또는 seg — 최소 1개 필요 (.nii / .nii.gz)"}
      </p>
      {!files.seg && hasMRI && (
        <p className="text-xs text-yellow-500 text-center">
          ⚠ seg 없음 — BraTS 자동 분할 후 분류 (CPU 모드, 수십 분 소요)
        </p>
      )}
    </div>
  );
}
