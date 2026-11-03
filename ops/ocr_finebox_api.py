"""独立 CPU OCR 细框 worker。仅本机 Unix socket；不修改现有 OCR 服务。"""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import base64
import hashlib
import io
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from picture.domain.ocr_finebox import MODEL_REVISION

_state = {"status":"loading", "model_revision":MODEL_REVISION, "device":"cpu", "threads":2, "calls":0}
_lock = threading.Lock()
_model = None


def load_model():
    global _model
    started = time.monotonic()
    try:
        from paddleocr import TextRecognition
        import numpy as np
        directory = Path(os.environ["OCR_FINEBOX_MODEL_DIR"])
        if not (directory/"inference.pdiparams").is_file():
            raise ValueError("local_model_missing")
        archive = directory.parent/"PP-OCRv5_mobile_rec_infer.tar"
        if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != MODEL_REVISION.split(":")[1]:
            raise ValueError("model_revision_mismatch")
        _model = TextRecognition(model_name="PP-OCRv5_mobile_rec", model_dir=str(directory),
                                 device="cpu", cpu_threads=2, enable_mkldnn=False, enable_hpi=False)
        # 首次预测预热也在 ready 前完成，不能让用户任务等待冷启动。
        _model.predict(np.full((48, 160, 3), 255, dtype=np.uint8), return_word_box=True)
        _state.update(status="ready", load_seconds=time.monotonic()-started)
    except Exception as exc:
        _state.update(status="failed", error=type(exc).__name__+": "+str(exc))


@asynccontextmanager
async def lifespan(app):
    thread = threading.Thread(target=load_model, daemon=True, name="finebox-model-load")
    thread.start()
    yield


app = FastAPI(title="CPU OCR finebox worker", lifespan=lifespan)


class RecognizeRequest(BaseModel):
    image_png: str = Field(max_length=6_000_000)
    model_revision: str


@app.get("/health")
def health():
    return dict(_state)


@app.get("/ready")
def ready():
    if _state["status"] != "ready":
        raise HTTPException(503, detail=_state["status"])
    return dict(_state)


@app.post("/recognize")
def recognize(request: RecognizeRequest):
    if _state["status"] != "ready":
        raise HTTPException(503, detail="model_not_ready")
    if request.model_revision != MODEL_REVISION:
        raise HTTPException(409, detail="model_revision_mismatch")
    if not _lock.acquire(blocking=False):
        raise HTTPException(429, detail="cpu_worker_busy")
    try:
        import numpy as np
        from PIL import Image
        from paddlex.inference.pipelines.components import cal_ocr_word_box
        data = base64.b64decode(request.image_png, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.width < 2 or image.height < 2 or image.width > 4096 or image.height > 512:
                raise ValueError("invalid_crop_size_or_format")
            array = np.asarray(image.convert("RGB"))[:,:,::-1].copy()
        h, w = array.shape[:2]
        started = time.monotonic()
        result = _model.predict(array, return_word_box=True)[0]
        text, info = result["rec_text"]
        # 使用实际裁片坐标范围，保持原始后处理结果，不增加补边/膨胀。
        contents, polygons = cal_ocr_word_box(text, np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype=np.float32), info)
        words = [{"text":word, "polygon":np.asarray(poly,dtype=float).tolist()} for word,poly in zip(contents,polygons)]
        if len(contents) != len(polygons):
            raise ValueError("word_polygon_count_mismatch")
        _state["calls"] += 1
        return {"model_revision":MODEL_REVISION, "text":text, "score":float(result["rec_score"]),
                "words":words, "ctc_word_info":json.loads(json.dumps(info, default=lambda x:x.tolist())), "crop_width":w, "crop_height":h,
                "elapsed_seconds":time.monotonic()-started}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, detail=type(exc).__name__+": "+str(exc)) from exc
    finally:
        _lock.release()
