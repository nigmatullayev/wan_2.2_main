# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""
FastAPI server for Wan2.2 video generation
RunPod Serverless compatible API
"""
import base64
import io
import logging
import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.utils.utils import merge_video_audio, save_video

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Wan2.2 Video Generation API",
    description="API for generating videos using Wan2.2 models",
    version="2.2.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model instances
models = {}
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/workspace/models")
TASK = os.getenv("TASK", "t2v-A14B")
OFFLOAD_MODEL = os.getenv("OFFLOAD_MODEL", "True").lower() == "true"
CONVERT_MODEL_DTYPE = os.getenv("CONVERT_MODEL_DTYPE", "True").lower() == "true"
T5_CPU = os.getenv("T5_CPU", "True").lower() == "true"


# Request/Response models
class TextToVideoRequest(BaseModel):
    prompt: str
    size: Optional[str] = "1280*720"
    frame_num: Optional[int] = None
    sampling_steps: Optional[int] = None
    guide_scale: Optional[float] = None
    seed: Optional[int] = -1
    sample_solver: Optional[str] = "unipc"
    n_prompt: Optional[str] = ""


class ImageToVideoRequest(BaseModel):
    prompt: str
    size: Optional[str] = "1280*720"
    frame_num: Optional[int] = None
    sampling_steps: Optional[int] = None
    guide_scale: Optional[float] = None
    seed: Optional[int] = -1
    sample_solver: Optional[str] = "unipc"
    n_prompt: Optional[str] = ""


class TextImageToVideoRequest(BaseModel):
    prompt: str
    size: Optional[str] = "1280*704"
    frame_num: Optional[int] = None
    sampling_steps: Optional[int] = None
    guide_scale: Optional[float] = None
    seed: Optional[int] = -1
    sample_solver: Optional[str] = "unipc"
    n_prompt: Optional[str] = ""


class SpeechToVideoRequest(BaseModel):
    prompt: str
    size: Optional[str] = "1024*704"
    sampling_steps: Optional[int] = None
    guide_scale: Optional[float] = None
    seed: Optional[int] = -1
    sample_solver: Optional[str] = "unipc"
    num_clip: Optional[int] = None
    infer_frames: Optional[int] = 80
    start_from_ref: Optional[bool] = False
    enable_tts: Optional[bool] = False
    tts_prompt_text: Optional[str] = None
    tts_text: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    task: str
    device: str
    checkpoint_dir: str
    models_loaded: bool


def load_model(task: str):
    """Load model for a specific task"""
    if task in models:
        logger.info(f"Model {task} already loaded")
        return models[task]
    
    logger.info(f"Loading model for task: {task}")
    cfg = WAN_CONFIGS[task]
    
    try:
        if "t2v" in task:
            model = wan.WanT2V(
                config=cfg,
                checkpoint_dir=CHECKPOINT_DIR,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=T5_CPU,
                convert_model_dtype=CONVERT_MODEL_DTYPE,
            )
        elif "ti2v" in task:
            model = wan.WanTI2V(
                config=cfg,
                checkpoint_dir=CHECKPOINT_DIR,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=T5_CPU,
                convert_model_dtype=CONVERT_MODEL_DTYPE,
            )
        elif "s2v" in task:
            model = wan.WanS2V(
                config=cfg,
                checkpoint_dir=CHECKPOINT_DIR,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=T5_CPU,
                convert_model_dtype=CONVERT_MODEL_DTYPE,
            )
        elif "i2v" in task:
            model = wan.WanI2V(
                config=cfg,
                checkpoint_dir=CHECKPOINT_DIR,
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=T5_CPU,
                convert_model_dtype=CONVERT_MODEL_DTYPE,
            )
        else:
            raise ValueError(f"Unsupported task: {task}")
        
        models[task] = model
        logger.info(f"Model {task} loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model {task}: {str(e)}")
        logger.error(traceback.format_exc())
        raise


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    logger.info("Starting Wan2.2 API server...")
    logger.info(f"Task: {TASK}")
    logger.info(f"Checkpoint directory: {CHECKPOINT_DIR}")
    logger.info(f"Device: {device}")
    
    # Check if checkpoint directory exists
    if not os.path.exists(CHECKPOINT_DIR):
        logger.warning(f"Checkpoint directory not found: {CHECKPOINT_DIR}")
        logger.warning("Please mount the checkpoint directory or set CHECKPOINT_DIR env var")
    else:
        try:
            load_model(TASK)
            logger.info("Model loaded successfully on startup")
        except Exception as e:
            logger.error(f"Failed to load model on startup: {str(e)}")
            logger.error("Model will be loaded on first request")


@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        task=TASK,
        device=str(device),
        checkpoint_dir=CHECKPOINT_DIR,
        models_loaded=TASK in models
    )


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "task": TASK,
        "device": str(device),
        "models_loaded": TASK in models
    }


@app.post("/api/v1/text-to-video")
async def text_to_video(request: TextToVideoRequest):
    """Generate video from text prompt"""
    try:
        task = TASK if "t2v" in TASK else "t2v-A14B"
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        # Set defaults from config
        size = SIZE_CONFIGS.get(request.size, SIZE_CONFIGS["1280*720"])
        frame_num = request.frame_num or cfg.frame_num
        sampling_steps = request.sampling_steps or cfg.sample_steps
        guide_scale = request.guide_scale or cfg.sample_guide_scale
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        n_prompt = request.n_prompt or cfg.sample_neg_prompt
        
        logger.info(f"Generating video: prompt='{request.prompt[:50]}...', size={size}")
        
        # Generate video
        video = model.generate(
            input_prompt=request.prompt,
            size=size,
            frame_num=frame_num,
            shift=cfg.sample_shift,
            sample_solver=request.sample_solver,
            sampling_steps=sampling_steps,
            guide_scale=guide_scale,
            n_prompt=n_prompt,
            seed=request.seed,
            offload_model=OFFLOAD_MODEL
        )
        
        # Save video to temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            output_path = tmp_file.name
        
        save_video(
            tensor=video[None],
            save_file=output_path,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )
        
        # Read video file and encode to base64
        with open(output_path, "rb") as f:
            video_bytes = f.read()
        video_base64 = base64.b64encode(video_bytes).decode("utf-8")
        
        # Clean up
        os.remove(output_path)
        del video
        
        return {
            "status": "success",
            "video": video_base64,
            "format": "mp4",
            "fps": cfg.sample_fps,
            "frames": frame_num,
            "size": request.size
        }
    except Exception as e:
        logger.error(f"Error generating video: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/image-to-video")
async def image_to_video(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    size: str = Form("1280*720"),
    frame_num: Optional[int] = Form(None),
    sampling_steps: Optional[int] = Form(None),
    guide_scale: Optional[float] = Form(None),
    seed: int = Form(-1),
    sample_solver: str = Form("unipc"),
    n_prompt: str = Form("")
):
    """Generate video from image and text prompt"""
    try:
        from PIL import Image
        
        task = TASK if "i2v" in TASK else "i2v-A14B"
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        # Read and process image
        image_bytes = await image.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Set defaults from config
        max_area = MAX_AREA_CONFIGS.get(size, MAX_AREA_CONFIGS["1280*720"])
        frame_num = frame_num or cfg.frame_num
        sampling_steps = sampling_steps or cfg.sample_steps
        guide_scale = guide_scale or cfg.sample_guide_scale
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        n_prompt = n_prompt or cfg.sample_neg_prompt
        
        logger.info(f"Generating video from image: prompt='{prompt[:50]}...', size={size}")
        
        # Generate video
        video = model.generate(
            prompt=prompt,
            img=img,
            max_area=max_area,
            frame_num=frame_num,
            shift=cfg.sample_shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            guide_scale=guide_scale,
            seed=seed,
            offload_model=OFFLOAD_MODEL
        )
        
        # Save video to temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            output_path = tmp_file.name
        
        save_video(
            tensor=video[None],
            save_file=output_path,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )
        
        # Read video file and encode to base64
        with open(output_path, "rb") as f:
            video_bytes = f.read()
        video_base64 = base64.b64encode(video_bytes).decode("utf-8")
        
        # Clean up
        os.remove(output_path)
        del video
        
        return {
            "status": "success",
            "video": video_base64,
            "format": "mp4",
            "fps": cfg.sample_fps,
            "frames": frame_num,
            "size": size
        }
    except Exception as e:
        logger.error(f"Error generating video: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/text-image-to-video")
async def text_image_to_video(
    prompt: str = Form(...),
    image: Optional[UploadFile] = File(None),
    size: str = Form("1280*704"),
    frame_num: Optional[int] = Form(None),
    sampling_steps: Optional[int] = Form(None),
    guide_scale: Optional[float] = Form(None),
    seed: int = Form(-1),
    sample_solver: str = Form("unipc"),
    n_prompt: str = Form("")
):
    """Generate video from text and optional image"""
    try:
        from PIL import Image
        
        task = TASK if "ti2v" in TASK else "ti2v-5B"
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        # Process image if provided
        img = None
        if image:
            image_bytes = await image.read()
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Set defaults from config
        size_tuple = SIZE_CONFIGS.get(size, SIZE_CONFIGS["1280*704"])
        max_area = MAX_AREA_CONFIGS.get(size, MAX_AREA_CONFIGS["1280*704"])
        frame_num = frame_num or cfg.frame_num
        sampling_steps = sampling_steps or cfg.sample_steps
        guide_scale = guide_scale or cfg.sample_guide_scale
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        n_prompt = n_prompt or cfg.sample_neg_prompt
        
        logger.info(f"Generating video: prompt='{prompt[:50]}...', size={size}, has_image={img is not None}")
        
        # Generate video
        video = model.generate(
            prompt=prompt,
            img=img,
            size=size_tuple,
            max_area=max_area,
            frame_num=frame_num,
            shift=cfg.sample_shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            guide_scale=guide_scale,
            seed=seed,
            offload_model=OFFLOAD_MODEL
        )
        
        # Save video to temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            output_path = tmp_file.name
        
        save_video(
            tensor=video[None],
            save_file=output_path,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )
        
        # Read video file and encode to base64
        with open(output_path, "rb") as f:
            video_bytes = f.read()
        video_base64 = base64.b64encode(video_bytes).decode("utf-8")
        
        # Clean up
        os.remove(output_path)
        del video
        
        return {
            "status": "success",
            "video": video_base64,
            "format": "mp4",
            "fps": cfg.sample_fps,
            "frames": frame_num,
            "size": size
        }
    except Exception as e:
        logger.error(f"Error generating video: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/speech-to-video")
async def speech_to_video(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    audio: Optional[UploadFile] = File(None),
    size: str = Form("1024*704"),
    sampling_steps: Optional[int] = Form(None),
    guide_scale: Optional[float] = Form(None),
    seed: int = Form(-1),
    sample_solver: str = Form("unipc"),
    num_clip: Optional[int] = Form(None),
    infer_frames: int = Form(80),
    start_from_ref: bool = Form(False),
    enable_tts: bool = Form(False),
    tts_prompt_text: Optional[str] = Form(None),
    tts_text: Optional[str] = Form(None)
):
    """Generate video from speech/audio, image and text prompt"""
    try:
        from PIL import Image
        
        task = TASK if "s2v" in TASK else "s2v-14B"
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        # Read and process image
        image_bytes = await image.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Save image temporarily
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_img:
            img.save(tmp_img.name)
            image_path = tmp_img.name
        
        # Process audio if provided
        audio_path = None
        if audio:
            audio_bytes = await audio.read()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
                tmp_audio.write(audio_bytes)
                audio_path = tmp_audio.name
        
        # Set defaults from config
        max_area = MAX_AREA_CONFIGS.get(size, MAX_AREA_CONFIGS["1024*704"])
        sampling_steps = sampling_steps or cfg.sample_steps
        guide_scale = guide_scale or cfg.sample_guide_scale
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        
        logger.info(f"Generating video from speech: prompt='{prompt[:50]}...', size={size}")
        
        # Generate video
        video = model.generate(
            input_prompt=prompt,
            ref_image_path=image_path,
            audio_path=audio_path,
            enable_tts=enable_tts,
            tts_prompt_text=tts_prompt_text,
            tts_text=tts_text,
            num_repeat=num_clip,
            max_area=max_area,
            infer_frames=infer_frames,
            shift=cfg.sample_shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            guide_scale=guide_scale,
            seed=seed,
            offload_model=OFFLOAD_MODEL,
            init_first_frame=start_from_ref
        )
        
        # Save video to temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            output_path = tmp_file.name
        
        save_video(
            tensor=video[None],
            save_file=output_path,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1)
        )
        
        # Merge audio if provided
        if audio_path and not enable_tts:
            try:
                merge_video_audio(video_path=output_path, audio_path=audio_path)
            except Exception as e:
                logger.warning(f"Failed to merge audio: {str(e)}")
        
        # Read video file and encode to base64
        with open(output_path, "rb") as f:
            video_bytes = f.read()
        video_base64 = base64.b64encode(video_bytes).decode("utf-8")
        
        # Clean up
        os.remove(output_path)
        if image_path:
            os.remove(image_path)
        if audio_path:
            os.remove(audio_path)
        del video
        
        return {
            "status": "success",
            "video": video_base64,
            "format": "mp4",
            "fps": cfg.sample_fps,
            "size": size
        }
    except Exception as e:
        logger.error(f"Error generating video: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)

