"""
FastAPI 라우터:
POST /api/predict                       — 파일 업로드 → 백그라운드 예측 시작, job_id 즉시 반환
GET  /api/predict/status/{id}           — 예측 진행 상태 폴링
GET  /api/files/{id}/{mod}              — .nii / .nii.gz 서빙 (NiiVue용)
POST /api/report/{id}                   — RAG 보고서 생성
GET  /api/subjects/{id}/modalities      — 실제 존재하는 모달리티 목록 반환
GET  /api/history                       — 예측 이력 조회
GET  /api/history/{id}                  — 단건 조회
"""
import asyncio
import uuid
import shutil
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, Body
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel

from core.config import settings
from db.database import get_db
from db import crud
from pipeline.predict import run_prediction, run_prediction_hybrid, run_prediction_no_seg, run_prediction_cnn
from rag.report_generator import generate_report
from services.trial_matching import fetch_trials
from services.radiogenomics import predict_radiogenomics
from services.mdt_agents import run_mdt, _call_llm as _mdt_call_llm

router = APIRouter(prefix="/api")

ALLOWED_MODALITIES = {"t1n", "t1c", "t2f", "t2w", "seg"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB

# ─── 인메모리 Job 저장소 ─────────────────────────────────────────────────────
# { job_id: { status, result, error, subject_id, file_exts } }
_jobs: dict[str, dict] = {}

# ML 추론을 한 번에 하나씩만 실행 — CPU 집약적 작업의 동시 실행 방지
# Semaphore는 첫 요청 시 event loop 안에서 생성 (Python 3.10+ DeprecationWarning 방지)
_inference_sem: asyncio.Semaphore | None = None

def _get_inference_sem() -> asyncio.Semaphore:
    global _inference_sem
    if _inference_sem is None:
        _inference_sem = asyncio.Semaphore(1)
    return _inference_sem

# 백그라운드 Task 참조 보관 — GC로 인한 조기 취소 방지
_bg_tasks: set[asyncio.Task] = set()


def _get_nii_ext(filename: str) -> str:
    if filename and filename.endswith(".nii.gz"):
        return ".nii.gz"
    return ".nii"


def _find_nii_file(directory: Path, name: str) -> Path | None:
    for ext in (".nii.gz", ".nii"):
        p = directory / f"{name}{ext}"
        if p.exists():
            return p
    return None


async def _save_upload(upload: "UploadFile", out_dir: Path, name: str) -> tuple[Path, str]:
    """UploadFile 저장. DICOM zip이면 NIfTI로 자동 변환."""
    filename = upload.filename or ""
    if filename.lower().endswith(".zip"):
        from utils.dicom_converter import dicom_zip_to_nifti
        nii_path = await asyncio.to_thread(
            dicom_zip_to_nifti, upload.file, out_dir, name
        )
        ext = ".nii.gz" if nii_path.name.endswith(".nii.gz") else ".nii"
        return nii_path, ext
    else:
        ext = _get_nii_ext(filename)
        out = out_dir / f"{name}{ext}"
        with open(out, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        return out, ext


async def _generate_seg_async(subject_id: str, mri_paths: dict):
    """CNN 분류 완료 후 백그라운드에서 SegResNet으로 세그 생성 (뷰어 오버레이용)"""
    import shutil as _shutil
    from loguru import logger
    try:
        from pipeline.segresnet_infer import run_segresnet_inference
        # 없는 채널은 있는 채널로 대체
        t1c = mri_paths.get("t1c") or mri_paths.get("t1n")
        t1n = mri_paths.get("t1n") or mri_paths.get("t1c")
        t2f = mri_paths.get("t2f") or mri_paths.get("t2w")
        t2w = mri_paths.get("t2w") or mri_paths.get("t2f")
        if not (t1c and t2f):
            logger.warning(f"[{subject_id}] SegResNet: T1(c/n)과 T2(f/w) 최소 하나씩 필요 — 세그 생성 불가")
            return
        resolved = {"t1c": t1c, "t1n": t1n, "t2f": t2f, "t2w": t2w}
        out_dir = settings.upload_path / subject_id / "segresnet"
        seg_path = await asyncio.to_thread(
            run_segresnet_inference,
            mri_paths=resolved,
            subject_id=subject_id,
            output_dir=out_dir,
        )
        upload_seg = settings.upload_path / subject_id / "seg.nii.gz"
        _shutil.copy2(seg_path, upload_seg)
        logger.info(f"[{subject_id}] SegResNet 세그 생성 완료 → 뷰어 오버레이 준비")

        # ── seg에서 조직 비율 계산 → DB features 업데이트 ───────────────────
        try:
            import nibabel as _nib
            import numpy as _np
            seg_nii = _nib.load(str(upload_seg))
            seg_arr = _np.asarray(seg_nii.dataobj, dtype=_np.int16)
            total = int((seg_arr > 0).sum())
            if total > 0:
                et_ratio  = float((seg_arr == 3).sum() / total)
                ed_ratio  = float((seg_arr == 2).sum() / total)
                ncr_ratio = float((seg_arr == 1).sum() / total)
            else:
                et_ratio = ed_ratio = ncr_ratio = 0.0
            vox_vol_mm3 = abs(float(_np.linalg.det(seg_nii.affine[:3, :3])))
            total_mm3 = total * vox_vol_mm3

            record = await crud.get_prediction_by_subject_id(subject_id)
            if record:
                pk = record.prediction.lower()
                new_features = dict(record.features or {})
                new_features.update({
                    f"{pk}_et_ratio":         et_ratio,
                    f"{pk}_edema_ratio":       ed_ratio,
                    f"{pk}_core_ratio":        ncr_ratio,
                    f"{pk}_total_voxels":      total,
                    f"{pk}_total_volume_mm3":  total_mm3,
                })
                await crud.update_record_fields(record.id, features=new_features)
                logger.info(
                    f"[{subject_id}] features 업데이트 — "
                    f"ET={et_ratio:.1%} ED={ed_ratio:.1%} NCR={ncr_ratio:.1%}"
                )
        except Exception as fe:
            logger.warning(f"[{subject_id}] features 업데이트 실패: {fe}")
    except Exception as e:
        logger.warning(f"[{subject_id}] SegResNet 백그라운드 세그 생성 실패: {e}")


async def _run_job(job_id: str, subject_id: str, seg_path, mri_paths: dict):
    """백그라운드 예측 태스크 — 완료 즉시 DB 저장 (서버 재시작 대비)"""
    async with _get_inference_sem():  # 동시 ML 추론 1개로 제한
        try:
            if settings.classifier_type == "cnn":
                # End-to-End 3D CNN: T1c 패치 직접 분류
                result = await asyncio.to_thread(
                    run_prediction_cnn, subject_id, mri_paths, seg_path
                )
                # seg 없이 MRI만 업로드된 경우 SegResNet으로 세그 자동 생성
                if seg_path is None and mri_paths and not result.get("generated_seg"):
                    _task = asyncio.create_task(
                        _generate_seg_async(subject_id, mri_paths)
                    )
                    _bg_tasks.add(_task)
                    _task.add_done_callback(_bg_tasks.discard)
            elif seg_path is not None and mri_paths:
                # hybrid: seg + MRI 모두 제공 → GLI는 업로드 seg, MEN/MET는 BraTS Docker
                result = await asyncio.to_thread(run_prediction_hybrid, subject_id, seg_path, mri_paths)
            elif seg_path is not None:
                result = await asyncio.to_thread(run_prediction, subject_id, seg_path)
            else:
                result = await asyncio.to_thread(run_prediction_no_seg, subject_id, mri_paths)

            # predictions 테이블 저장
            record = await crud.create_prediction(
                {
                    "subject_id": subject_id,
                    "prediction": result["prediction"],
                    "confidence": result["confidence"],
                    "gli_prob": result["gli_prob"],
                    "men_prob": result["men_prob"],
                    "met_prob": result["met_prob"],
                    "features": result["features"],
                }
            )
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result"] = result
            _jobs[job_id]["record_id"] = record.id
            # jobs 테이블 업데이트
            await crud.update_job(job_id, status="done", prediction_record_id=record.id)
        except Exception as e:
            from loguru import logger
            logger.error(f"[{subject_id}] 백그라운드 예측 실패: {e}")
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(e)
            await crud.update_job(job_id, status="failed", error=str(e))


# ─── 예측 시작 ────────────────────────────────────────────────────────────────

@router.post("/predict")
async def predict(
    seg: UploadFile = File(None),
    t1c: UploadFile = File(None),
    t1n: UploadFile = File(None),
    t2f: UploadFile = File(None),
    t2w: UploadFile = File(None),
):
    mri_uploads = {
        name: upload
        for name, upload in [("t1c", t1c), ("t1n", t1n), ("t2f", t2f), ("t2w", t2w)]
        if upload is not None
    }
    if seg is None and not mri_uploads:
        raise HTTPException(
            status_code=400,
            detail="seg 또는 MRI 파일(t1c/t1n/t2f/t2w) 중 최소 1개가 필요합니다.",
        )

    # 파일 크기 제한 검사
    for name, upload in [("seg", seg), *mri_uploads.items()]:
        if upload is not None and upload.size is not None and upload.size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{name}: 파일 크기({upload.size // (1024 * 1024)}MB)가 500MB 제한을 초과합니다.",
            )

    subject_id = str(uuid.uuid4())
    subj_dir = settings.upload_path / subject_id
    subj_dir.mkdir(parents=True, exist_ok=True)

    # ── 파일 저장 (NIfTI 직접 업로드 또는 DICOM zip 자동 변환) ──────────────
    seg_path = None
    file_exts: dict[str, str] = {}

    if seg is not None:
        seg_path, ext = await _save_upload(seg, subj_dir, "seg")
        file_exts["seg"] = ext

    mri_paths = {}
    for mod_name, upload in mri_uploads.items():
        nii_path, ext = await _save_upload(upload, subj_dir, mod_name)
        mri_paths[mod_name] = nii_path
        file_exts[mod_name] = ext

    # ── 백그라운드 예측 시작 ─────────────────────────────────────────────────
    job_id = str(uuid.uuid4())  # subject_id와 별개 UUID (재분류·비교 확장성)
    if seg_path and mri_paths:
        mode_str = "hybrid"
    elif seg_path:
        mode_str = "seg"
    else:
        mode_str = "no_seg"
    _jobs[job_id] = {
        "status": "running",
        "result": None,
        "error": None,
        "subject_id": subject_id,
        "file_exts": file_exts,
        "mode": mode_str,
    }
    await crud.create_job(job_id, subject_id, mode_str, file_exts)
    _job_task = asyncio.create_task(_run_job(job_id, subject_id, seg_path, mri_paths))
    _bg_tasks.add(_job_task)
    _job_task.add_done_callback(_bg_tasks.discard)

    return {
        "job_id": job_id,
        "subject_id": subject_id,
        "status": "running",
        "file_exts": file_exts,
        "mode": "seg" if seg_path else "no_seg",
    }


# ─── 예측 상태 폴링 ───────────────────────────────────────────────────────────

@router.get("/predict/status/{job_id}")
async def predict_status(job_id: str, db: AsyncSession = Depends(get_db)):
    job = _jobs.get(job_id)

    # ── 메모리에 없으면 jobs 테이블에서 복구 (서버 재시작 후 폴링 재개용) ──────
    if not job:
        db_job = await crud.get_job(job_id)
        if db_job:
            if db_job.status == "running":
                return {"status": "running", "subject_id": db_job.subject_id}
            if db_job.status == "failed":
                raise HTTPException(status_code=500, detail=f"예측 실패: {db_job.error}")
            # done: predictions 테이블에서 결과 조회
            record_id = db_job.prediction_record_id
            record = await crud.get_prediction_by_subject_id(db_job.subject_id)
            if record:
                return {
                    "status": "done",
                    "record_id": record_id or record.id,
                    "subject_id": record.subject_id,
                    "prediction": record.prediction,
                    "confidence": record.confidence,
                    "probabilities": {
                        "GLI": record.gli_prob,
                        "MEN": record.men_prob,
                        "MET": record.met_prob,
                    },
                    "features": record.features or {},
                    "mode": db_job.mode or "unknown",
                    "file_exts": db_job.file_exts or {},
                }
        return {"status": "running", "subject_id": job_id}

    if job["status"] == "running":
        return {"status": "running", "subject_id": job["subject_id"]}

    if job["status"] == "failed":
        err = job.pop("error", "알 수 없는 오류")
        _jobs.pop(job_id, None)
        raise HTTPException(status_code=500, detail=f"예측 실패: {err}")

    # done → 백그라운드 태스크가 이미 DB에 저장함, record_id만 꺼내 반환
    result = job["result"]
    subject_id = job["subject_id"]
    file_exts = job["file_exts"]
    mode = job.get("mode", "seg")
    record_id = job.get("record_id")
    _jobs.pop(job_id, None)

    # record_id가 없으면 (예외 상황) DB에서 조회
    if not record_id:
        rec = await crud.get_prediction_by_subject_id(subject_id)
        record_id = rec.id if rec else None

    return {
        "status": "done",
        "record_id": record_id,
        "subject_id": subject_id,
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "probabilities": {
            "GLI": result["gli_prob"],
            "MEN": result["men_prob"],
            "MET": result["met_prob"],
        },
        "features": result.get("features", {}),
        "mode": mode,
        "file_exts": file_exts,
        "generated_seg": result.get("generated_seg", False),
    }


# ─── 파일 서빙 (NiiVue용) ────────────────────────────────────────────────────

def _validate_subject_id(subject_id: str) -> None:
    """Path traversal 방지 — UUID 형식만 허용"""
    try:
        uuid.UUID(subject_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="잘못된 subject_id 형식")


@router.get("/files/{subject_id}/{modality}")
async def get_file(subject_id: str, modality: str):
    _validate_subject_id(subject_id)
    if modality not in ALLOWED_MODALITIES:
        raise HTTPException(status_code=400, detail=f"허용 모달리티: {ALLOWED_MODALITIES}")

    nii_path = _find_nii_file(settings.upload_path / subject_id, modality)
    if nii_path is None:
        raise HTTPException(status_code=404, detail=f"파일 없음: {subject_id}/{modality}")

    filename = f"{subject_id}-{modality}.nii.gz" if nii_path.name.endswith(".nii.gz") else f"{subject_id}-{modality}.nii"
    media_type = "application/gzip" if nii_path.name.endswith(".nii.gz") else "application/octet-stream"

    allowed_origins = settings.cors_origins
    cors_header = allowed_origins if allowed_origins != "*" else "*"
    return FileResponse(
        path=str(nii_path),
        media_type=media_type,
        filename=filename,
        headers={"Access-Control-Allow-Origin": cors_header},
    )


# ─── RAG 보고서 생성 ─────────────────────────────────────────────────────────

@router.post("/report/{record_id}")
async def create_report(record_id: int, db: AsyncSession = Depends(get_db)):
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    if record.report:
        return {"record_id": record_id, "report": record.report}

    report = await generate_report(
        prediction=record.prediction,
        confidence=record.confidence,
        gli_prob=record.gli_prob,
        men_prob=record.men_prob,
        met_prob=record.met_prob,
        features=record.features,
    )

    updated = await crud.update_report(db, record_id, report)
    return {"record_id": record_id, "report": updated.report}


# ─── 파일 존재 확인 ──────────────────────────────────────────────────────────

@router.get("/subjects/{subject_id}/modalities")
async def get_subject_modalities(subject_id: str):
    """subject_id 디렉토리에서 실제 존재하는 모달리티·확장자 반환 (히스토리 복원용)"""
    _validate_subject_id(subject_id)
    base_dir = settings.upload_path / subject_id
    if not base_dir.exists():
        return {"modalities": [], "file_exts": {}}
    modalities = []
    file_exts: dict[str, str] = {}
    for mod in ALLOWED_MODALITIES:
        p = _find_nii_file(base_dir, mod)
        if p is not None:
            modalities.append(mod)
            file_exts[mod] = ".nii.gz" if p.name.endswith(".nii.gz") else ".nii"
    return {"modalities": modalities, "file_exts": file_exts}


# ─── 이력 조회 ───────────────────────────────────────────────────────────────

@router.get("/history")
async def get_history(skip: int = 0, limit: int = 50, db: AsyncSession = Depends(get_db)):
    records = await crud.get_history(db, skip=skip, limit=limit)
    return [r.to_dict() for r in records]


@router.get("/history/{record_id}")
async def get_history_item(record_id: int, db: AsyncSession = Depends(get_db)):
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="기록 없음")
    return record.to_dict()


# ─── Clinical Trial Matching ──────────────────────────────────────────────────

@router.get("/trials/{record_id}")
async def get_clinical_trials(record_id: int, db: AsyncSession = Depends(get_db)):
    """종양 유형 기반 모집 중 임상시험 조회 (ClinicalTrials.gov API v2)"""
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    molecular = record.radiogenomics  # 선행 radiogenomics 결과 활용 (있으면)
    molecular_markers: dict | None = None
    if molecular and record.prediction == "GLI":
        for est in molecular.get("molecular_estimates", []):
            if "IDH" in est.get("marker", ""):
                idh_val = est.get("prediction", "")
                if "wild-type" in idh_val:
                    molecular_markers = {"idh_status": "wild-type"}
                elif "mutant" in idh_val:
                    molecular_markers = {"idh_status": "mutant"}
                break

    trials = await fetch_trials(record.prediction, molecular_markers)
    return {
        "record_id": record_id,
        "prediction": record.prediction,
        "trials": trials,
        "total": len(trials),
    }


# ─── Ontology: 차감별 진단 추론 ──────────────────────────────────────────────

@router.get("/ontology/reasoning/{record_id}")
async def get_ontology_reasoning(record_id: int, db: AsyncSession = Depends(get_db)):
    """
    OWL 추론기 기반 차감별 진단 (Differential Diagnosis)
    RadLex / NCI Thesaurus / SNOMED CT 주석 포함

    Returns:
        {
            record_id, prediction, differential_diagnosis: {
                primary: {tumor_type, probability, nci_code, sct_id,
                          supporting_rules, opposing_rules},
                differentials: [...],
                ontology_flags: {...},
                reasoning_path: [...],
                snomed_findings: [...],
                treatment_recommendation: [...],
                disclaimer: "..."
            }
        }
    """
    from ontology.ontology_manager import ontology_manager

    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    prediction_stub = {
        "prediction": record.prediction,
        "confidence": record.confidence,
        "gli_prob": record.gli_prob,
        "men_prob": record.men_prob,
        "met_prob": record.met_prob,
        "features": record.features or {},
    }

    diff_summary = ontology_manager.get_differential_summary(prediction_stub)
    return {
        "record_id": record_id,
        "prediction": record.prediction,
        "differential_diagnosis": diff_summary,
    }


@router.get("/ontology/enrich/{record_id}")
async def get_ontology_enriched(record_id: int, db: AsyncSession = Depends(get_db)):
    """
    예측 결과에 RadLex / NCI Thesaurus / SNOMED CT 전체 주석 반환
    (개발/디버깅용)
    """
    from ontology.ontology_manager import ontology_manager

    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    prediction_stub = {
        "prediction": record.prediction,
        "confidence": record.confidence,
        "gli_prob": record.gli_prob,
        "men_prob": record.men_prob,
        "met_prob": record.met_prob,
        "features": record.features or {},
    }
    enriched = ontology_manager.enrich_prediction_result(prediction_stub)
    # DifferentialDiagnosisResult 객체 직렬화
    ont = enriched.get("ontology", {})
    if "differential_diagnosis" in ont and ont["differential_diagnosis"] is not None:
        from ontology.owl_reasoner import DifferentialDiagnosisResult
        dd = ont["differential_diagnosis"]
        if isinstance(dd, DifferentialDiagnosisResult):
            ont["differential_diagnosis"] = {
                "primary": {
                    "tumor_type": dd.primary.tumor_type,
                    "probability": dd.primary.probability,
                    "confidence_level": dd.primary.confidence_level,
                    "nci_code": dd.primary.nci_code,
                    "sct_id": dd.primary.sct_id,
                    "supporting_rules": dd.primary.supporting_rules,
                    "opposing_rules": dd.primary.opposing_rules,
                },
                "differentials": [
                    {
                        "tumor_type": d.tumor_type,
                        "probability": d.probability,
                        "nci_code": d.nci_code,
                    }
                    for d in dd.differentials
                ],
                "reasoning_path": dd.reasoning_path,
                "ontology_flags": dd.ontology_flags,
            }
    return {"record_id": record_id, "ontology": ont}


# ─── Radiogenomics ───────────────────────────────────────────────────────────

@router.post("/radiogenomics/{record_id}")
async def create_radiogenomics(record_id: int, db: AsyncSession = Depends(get_db)):
    """MRI 특징 → 분자 마커 추정 (IDH, MGMT, 등급)"""
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    if record.radiogenomics:
        return {"record_id": record_id, "radiogenomics": record.radiogenomics}

    if not record.features:
        raise HTTPException(status_code=422, detail="특징 데이터 없음 (features가 비어 있음)")

    result = predict_radiogenomics(record.prediction, record.features)
    result_dict = result.to_dict()

    await crud.update_record_fields(record_id, radiogenomics=result_dict)
    return {"record_id": record_id, "radiogenomics": result_dict}


# ─── Multi-Agent MDT ─────────────────────────────────────────────────────────

@router.post("/mdt/{record_id}")
async def create_mdt_report(record_id: int, db: AsyncSession = Depends(get_db)):
    """다학제 협진(MDT) 멀티 에이전트 보고서 생성 (4 specialist + orchestrator)"""
    from loguru import logger

    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    # 캐시 히트: 저장된 opinions도 함께 반환 (프론트엔드 카드 렌더링용)
    if record.mdt_report:
        return {
            "record_id": record_id,
            "mdt_report": record.mdt_report,
            "opinions": record.mdt_opinions or {},
        }

    # 방사선 소견 없이 MDT 생성 시 경고 (degraded 출력 가능성 알림)
    if not record.report:
        logger.warning(
            f"MDT record_id={record_id}: 방사선 소견 보고서 없음 — "
            "RAG 연동 품질 저하. POST /api/report/{id} 먼저 호출 권장."
        )

    mdt_result = await run_mdt(
        prediction=record.prediction,
        confidence=record.confidence,
        gli_prob=record.gli_prob,
        men_prob=record.men_prob,
        met_prob=record.met_prob,
        features=record.features,
        radiogenomics=record.radiogenomics,
        radiology_report=record.report,
    )

    await crud.update_record_fields(
        record_id,
        mdt_report=mdt_result["mdt_report"],
        mdt_opinions=mdt_result["opinions"],
    )
    return {
        "record_id": record_id,
        "mdt_report": mdt_result["mdt_report"],
        "opinions": mdt_result["opinions"],
    }


# ─── MDT 스트리밍 SSE ────────────────────────────────────────────────────────

_SPECIALTY_MAP = {a["role"]: a["specialty"] for a in [
    {"role": "radiology",          "specialty": "신경방사선과"},
    {"role": "neurosurgery",       "specialty": "신경외과"},
    {"role": "radiation_oncology", "specialty": "방사선종양학과"},
    {"role": "neuro_oncology",     "specialty": "신경종양내과"},
]}
_ROLE_ORDER = list(_SPECIALTY_MAP.keys())


@router.get("/mdt/{record_id}/stream")
async def stream_mdt_report(record_id: int, db: AsyncSession = Depends(get_db)):
    """MDT 보고서를 SSE(Server-Sent Events)로 실시간 스트리밍."""
    import json
    from loguru import logger

    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    if not record.report:
        logger.warning(f"MDT stream record_id={record_id}: 방사선 소견 없음 — 품질 저하 가능")

    # DB 세션 의존성 종료 전 필요한 모든 데이터 추출
    snap = {
        "id": record.id,
        "prediction": record.prediction,
        "confidence": record.confidence,
        "gli_prob": record.gli_prob,
        "men_prob": record.men_prob,
        "met_prob": record.met_prob,
        "features": record.features,
        "radiogenomics": record.radiogenomics,
        "report": record.report,
        "mdt_report": record.mdt_report,
        "mdt_opinions": record.mdt_opinions or {},
    }
    is_cached = bool(snap["mdt_report"])

    async def _generate():
        if is_cached:
            # 캐시 재생: 각 에이전트 카드를 0.3초 간격으로 순차 방출
            yield f"data: {json.dumps({'type': 'phase', 'phase': 'round1', 'message': '1차 소견 (저장된 결과 재생)'})}\n\n"
            for role in _ROLE_ORDER:
                text = snap["mdt_opinions"].get(role)
                if text:
                    await asyncio.sleep(0.3)
                    yield f"data: {json.dumps({'type': 'round1', 'role': role, 'specialty': _SPECIALTY_MAP.get(role, role), 'text': text})}\n\n"
            yield f"data: {json.dumps({'type': 'complete', 'mdt_report': snap['mdt_report'], 'opinions': snap['mdt_opinions']})}\n\n"
            return

        # 신규 생성: run_mdt 를 event_queue 모드로 실행
        queue = asyncio.Queue()

        async def _run():
            try:
                result = await run_mdt(
                    prediction=snap["prediction"],
                    confidence=snap["confidence"],
                    gli_prob=snap["gli_prob"],
                    men_prob=snap["men_prob"],
                    met_prob=snap["met_prob"],
                    features=snap["features"],
                    radiogenomics=snap["radiogenomics"],
                    radiology_report=snap["report"],
                    event_queue=queue,
                )
                await crud.update_record_fields(
                    snap["id"],
                    mdt_report=result["mdt_report"],
                    mdt_opinions=result["opinions"],
                )
            except Exception as e:
                await queue.put({"type": "error", "message": str(e)})

        mdt_task = asyncio.create_task(_run())

        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=180.0)
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'type': 'error', 'message': 'MDT 생성 타임아웃 (3분)'})}\n\n"
                    break
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in ("complete", "error"):
                    break
        finally:
            # complete 이벤트 수신 후에도 _run()이 crud.update_record_fields()를
            # 아직 실행 중일 수 있으므로 취소 대신 완료를 기다린다 (최대 15초).
            if not mdt_task.done():
                try:
                    await asyncio.wait_for(mdt_task, timeout=15.0)
                except Exception:
                    mdt_task.cancel()

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# ─── MDT What-if 채팅 ────────────────────────────────────────────────────────

class MDTChatRequest(BaseModel):
    question: str


@router.post("/mdt/{record_id}/chat")
async def mdt_chat(record_id: int, req: MDTChatRequest, db: AsyncSession = Depends(get_db)):
    """MDT 컨텍스트를 유지한 채 가상 시나리오 질문에 답변."""
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")
    if not record.mdt_report:
        raise HTTPException(status_code=422, detail="MDT 보고서를 먼저 생성하세요.")

    context = (
        f"환자 뇌 MRI AI 분석 결과:\n"
        f"- 종양 유형: {record.prediction} (신뢰도 {record.confidence:.1%})\n\n"
        f"다학제 협진 보고서 요약 (최근 2000자):\n"
        f"{record.mdt_report[:2000]}"
    )
    system = (
        "당신은 뇌종양 다학제 협진(MDT) AI 보조 시스템입니다. "
        "의사가 가상 시나리오('만약 ~라면?')나 추가 임상 질문을 할 때 "
        "근거 기반으로 간결하게 답변합니다. 한국어로만 답변하십시오. "
        "마크다운 기호(#, ##, *, **, --, ---)를 절대 사용하지 마십시오. "
        "이모지도 사용하지 마십시오. 일반 텍스트와 번호 목록(1. 2. 3.)만 사용하십시오."
    )
    prompt = f"{context}\n\n의사 질문: {req.question}"

    answer = await _mdt_call_llm(system, prompt, max_tokens=600)
    return {"question": req.question, "answer": answer}


# ─── MDT 환자 설명 모드 ───────────────────────────────────────────────────────

@router.post("/mdt/{record_id}/patient-mode")
async def get_patient_friendly_report(record_id: int, db: AsyncSession = Depends(get_db)):
    """MDT 보고서를 환자/보호자가 이해하기 쉬운 언어로 번역."""
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")
    if not record.mdt_report:
        raise HTTPException(status_code=422, detail="MDT 보고서를 먼저 생성하세요.")

    system = (
        "당신은 의료 커뮤니케이션 전문가입니다. "
        "복잡한 의학 보고서를 환자와 보호자가 쉽게 이해할 수 있도록 번역합니다. "
        "한국어로만 작성하십시오. "
        "마크다운 기호(#, ##, *, **, --, ---)를 절대 사용하지 마십시오. "
        "이모지도 사용하지 마십시오. 일반 텍스트와 번호 목록(1. 2. 3.)만 사용하십시오."
    )
    prompt = (
        "다음 의료 전문가용 MDT 보고서를 환자와 보호자를 위한 쉬운 언어로 번역하십시오.\n\n"
        "규칙:\n"
        "1. 의학 용어를 일상 언어로 대체 (예: '절제술' → '수술로 종양을 제거')\n"
        "2. 치료 계획을 단계별 번호 목록(1. 2. 3.)으로 단순화\n"
        "3. 각 치료의 목적을 한 문장으로 설명\n"
        "4. 걱정을 덜 수 있도록 따뜻하고 이해하기 쉬운 톤 유지\n"
        "5. 전체 400단어 이내\n\n"
        f"MDT 보고서:\n{record.mdt_report[:3000]}"
    )

    patient_text = await _mdt_call_llm(system, prompt, max_tokens=700)
    return {"patient_report": patient_text}


# ─── Longitudinal Tracking ───────────────────────────────────────────────────

@router.patch("/history/{record_id}/patient")
async def set_patient_info(
    record_id: int,
    patient_id: str,
    scan_date: str | None = None,
    scan_label: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    """분석 결과를 환자 케이스에 연결 (patient_id, scan_date, scan_label 설정)"""
    record = await crud.get_prediction_by_id(db, record_id)
    if not record:
        raise HTTPException(status_code=404, detail="예측 기록 없음")

    update_kwargs: dict = {"patient_id": patient_id}
    if scan_label:
        update_kwargs["scan_label"] = scan_label
    if scan_date:
        from datetime import datetime as dt
        try:
            parsed_date = dt.fromisoformat(scan_date)
            update_kwargs["scan_date"] = parsed_date
        except ValueError:
            raise HTTPException(status_code=422, detail=f"scan_date 형식 오류: {scan_date} (ISO 형식 사용)")

    updated = await crud.update_record_fields(record_id, **update_kwargs)
    return updated.to_dict()


@router.get("/patients/{patient_id}/timeline")
async def get_patient_timeline(patient_id: str):
    """환자의 모든 분석 결과를 시간 순으로 반환 + RANO 기준 반응도 계산"""
    records = await crud.get_patient_timeline(patient_id)
    if not records:
        return {"patient_id": patient_id, "timeline": [], "rano_assessments": []}

    timeline = []
    for rec in records:
        prefix = rec.prediction.lower()
        feats = rec.features or {}
        vol_ml = float(feats.get(f"{prefix}_total_volume_mm3", 0) or 0) / 1000
        timeline.append({
            "record_id": rec.id,
            "subject_id": rec.subject_id,
            "prediction": rec.prediction,
            "confidence": rec.confidence,
            "volume_ml": round(vol_ml, 3),
            "features": feats,
            "scan_date": rec.scan_date.isoformat() if rec.scan_date else None,
            "scan_label": rec.scan_label or f"Scan #{len(timeline)+1}",
            "created_at": rec.created_at.isoformat(),
        })

    # RANO 기준 반응도 계산 (기준선 대비)
    rano_assessments = _compute_rano(timeline)

    return {
        "patient_id": patient_id,
        "timeline": timeline,
        "rano_assessments": rano_assessments,
    }


def _compute_rano(timeline: list[dict]) -> list[dict]:
    """
    부피 기반 RANO 적응 기준 계산
    PR: ≥65% 감소 (≈ 50% 직경 감소)
    PD: ≥95% 증가 (≈ 25% 직경 증가)
    SD: PR과 PD 사이
    CR: 부피 < 0.1 ml
    """
    if len(timeline) < 2:
        return []

    baseline_vol = timeline[0]["volume_ml"]
    assessments = []

    for i, entry in enumerate(timeline[1:], start=1):
        vol = entry["volume_ml"]
        if baseline_vol <= 0:
            response = "CR" if vol < 0.1 else "PD"
            change_pct = None
        else:
            change_pct = round((vol - baseline_vol) / baseline_vol * 100, 1)
            if vol < 0.1:
                response = "CR"
            elif change_pct <= -65:
                response = "PR"
            elif change_pct >= 95:
                response = "PD"
            else:
                response = "SD"

        assessments.append({
            "scan_index": i,
            "scan_label": entry["scan_label"],
            "volume_ml": vol,
            "baseline_volume_ml": baseline_vol,
            "change_pct": change_pct,
            "rano_response": response,
            "rano_desc": {
                "CR": "완전 관해 (Complete Response)",
                "PR": "부분 관해 (Partial Response)",
                "SD": "안정 병변 (Stable Disease)",
                "PD": "진행 병변 (Progressive Disease)",
            }[response],
        })

    return assessments
