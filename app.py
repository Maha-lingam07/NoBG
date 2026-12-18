from __future__ import annotations

import io
import os
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("RMBG_ONNX", ROOT / "rmbg14_model_weights.onnx"))
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 40_000_000
INPUT_SIZE = 1024
ORT_THREADS = max(1, int(os.getenv("RMBG_ORT_THREADS", min(4, os.cpu_count() or 1))))

app = FastAPI(title="Clearcut", docs_url=None, redoc_url=None)
session: ort.InferenceSession | None = None
input_name: str | None = None
output_name: str | None = None
model_lock = threading.Lock()


@app.on_event("startup")
def load_model() -> None:
    global session, input_name, output_name
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"ONNX model not found: {MODEL_PATH}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = ORT_THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ready" if session is not None else "loading", "provider": "CPUExecutionProvider"}


@app.post("/api/remove-bg")
async def remove_background(image: UploadFile = File(...)) -> Response:
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(415, "Choose an image file to continue.")
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "This image is larger than 25 MB.")
    try:
        source = Image.open(io.BytesIO(content))
        source = ImageOps.exif_transpose(source).convert("RGB")
        if source.width * source.height > MAX_PIXELS:
            raise HTTPException(413, "This image is larger than 40 megapixels.")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(415, "That image could not be opened. Try a JPEG, PNG, or WebP.")

    resized = source.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)
    tensor = ((pixels / 255.0 - 0.5).transpose(2, 0, 1)[None, ...]).copy()
    try:
        with model_lock:
            assert session is not None and input_name is not None and output_name is not None
            prediction = session.run([output_name], {input_name: tensor})[0][0, 0]
            mask_image = Image.fromarray(prediction.astype(np.float32), mode="F")
            mask_image = mask_image.resize((source.width, source.height), Image.Resampling.BILINEAR)
            mask = np.asarray(mask_image, dtype=np.float32)
            lo, hi = float(mask.min()), float(mask.max())
            if hi - lo > 1e-6:
                mask = (mask - lo) / (hi - lo)
            else:
                mask = np.zeros_like(mask)
            mask = np.rint(mask * 255).clip(0, 255).astype(np.uint8)
    except Exception as exc:
        raise HTTPException(500, "The image could not be processed. Please try another image.") from exc

    source.putalpha(Image.fromarray(mask, mode="L"))
    output = io.BytesIO()
    source.save(output, format="PNG", optimize=False)
    return Response(output.getvalue(), media_type="image/png", headers={"Content-Disposition": 'attachment; filename="clearcut.png"', "Cache-Control": "no-store"})


@app.post("/api/export-gif")
async def export_gif(image: UploadFile = File(...), background: str = Form("transparent")) -> Response:
    """Encode the already-cut-out PNG as a still GIF without re-running inference."""
    content = await image.read(80 * 1024 * 1024 + 1)
    if len(content) > 80 * 1024 * 1024:
        raise HTTPException(413, "The cutout is too large to export as GIF.")
    try:
        cutout = Image.open(io.BytesIO(content)).convert("RGBA")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(415, "The cutout could not be opened for GIF export.")
    if cutout.width * cutout.height > MAX_PIXELS:
        raise HTTPException(413, "This image is larger than 40 megapixels.")

    if background != "transparent":
        if len(background) != 7 or not background.startswith("#"):
            raise HTTPException(400, "Choose a valid background color.")
        try:
            color = tuple(int(background[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            raise HTTPException(400, "Choose a valid background color.")
        flattened = Image.new("RGB", cutout.size, color)
        flattened.paste(cutout, mask=cutout.getchannel("A"))
        indexed = flattened.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    else:
        alpha = cutout.getchannel("A")
        opaque = Image.new("RGB", cutout.size, (255, 255, 255))
        opaque.paste(cutout, mask=alpha)
        indexed = opaque.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        indexed.paste(255, mask=alpha.point(lambda value: 255 if value < 128 else 0))
        indexed.info["transparency"] = 255

    output = io.BytesIO()
    save_options = {"format": "GIF", "optimize": True}
    if "transparency" in indexed.info:
        save_options["transparency"] = indexed.info["transparency"]
    indexed.save(output, **save_options)
    return Response(output.getvalue(), media_type="image/gif", headers={"Content-Disposition": 'attachment; filename="nobg.gif"', "Cache-Control": "no-store"})


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((ROOT / "index.html").read_text(encoding="utf-8"))
