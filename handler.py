# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""
RunPod Serverless Handler for Wan2.2
This handler processes jobs from RunPod Serverless
"""
import base64
import io
import json
import logging
import os
import sys
import tempfile
import traceback
from typing import Dict, Any

import runpod
import torch
from PIL import Image

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS
from wan.utils.utils import merge_video_audio, save_video

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Configuration
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/workspace/models")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OFFLOAD_MODEL = os.getenv("OFFLOAD_MODEL", "True").lower() == "true"
CONVERT_MODEL_DTYPE = os.getenv("CONVERT_MODEL_DTYPE", "True").lower() == "true"
T5_CPU = os.getenv("T5_CPU", "True").lower() == "true"

# Global model instances
models = {}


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


def process_text_to_video(job: Dict[str, Any]) -> Dict[str, Any]:
    """Process text-to-video generation job"""
    try:
        input_data = job.get("input", {})
        task = input_data.get("task", "t2v-A14B")
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        prompt = input_data["prompt"]
        size = input_data.get("size", "1280*720")
        frame_num = input_data.get("frame_num", cfg.frame_num)
        sampling_steps = input_data.get("sampling_steps", cfg.sample_steps)
        guide_scale = input_data.get("guide_scale", cfg.sample_guide_scale)
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        seed = input_data.get("seed", -1)
        sample_solver = input_data.get("sample_solver", "unipc")
        n_prompt = input_data.get("n_prompt", cfg.sample_neg_prompt)
        
        size_tuple = SIZE_CONFIGS.get(size, SIZE_CONFIGS["1280*720"])
        
        logger.info(f"Generating video: prompt='{prompt[:50]}...', size={size}")
        
        # Generate video
        video = model.generate(
            input_prompt=prompt,
            size=size_tuple,
            frame_num=frame_num,
            shift=cfg.sample_shift,
            sample_solver=sample_solver,
            sampling_steps=sampling_steps,
            guide_scale=guide_scale,
            n_prompt=n_prompt,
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
        
        # Read video and encode to base64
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
        logger.error(f"Error in text-to-video: {str(e)}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}


def process_image_to_video(job: Dict[str, Any]) -> Dict[str, Any]:
    """Process image-to-video generation job"""
    try:
        input_data = job.get("input", {})
        task = input_data.get("task", "i2v-A14B")
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        prompt = input_data["prompt"]
        image_data = input_data["image"]  # Base64 encoded image
        size = input_data.get("size", "1280*720")
        frame_num = input_data.get("frame_num", cfg.frame_num)
        sampling_steps = input_data.get("sampling_steps", cfg.sample_steps)
        guide_scale = input_data.get("guide_scale", cfg.sample_guide_scale)
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        seed = input_data.get("seed", -1)
        sample_solver = input_data.get("sample_solver", "unipc")
        n_prompt = input_data.get("n_prompt", cfg.sample_neg_prompt)
        
        # Decode image
        image_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        max_area = MAX_AREA_CONFIGS.get(size, MAX_AREA_CONFIGS["1280*720"])
        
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
        
        # Read video and encode to base64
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
        logger.error(f"Error in image-to-video: {str(e)}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}


def process_text_image_to_video(job: Dict[str, Any]) -> Dict[str, Any]:
    """Process text-image-to-video generation job"""
    try:
        input_data = job.get("input", {})
        task = input_data.get("task", "ti2v-5B")
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        prompt = input_data["prompt"]
        image_data = input_data.get("image")  # Optional base64 encoded image
        size = input_data.get("size", "1280*704")
        frame_num = input_data.get("frame_num", cfg.frame_num)
        sampling_steps = input_data.get("sampling_steps", cfg.sample_steps)
        guide_scale = input_data.get("guide_scale", cfg.sample_guide_scale)
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        seed = input_data.get("seed", -1)
        sample_solver = input_data.get("sample_solver", "unipc")
        n_prompt = input_data.get("n_prompt", cfg.sample_neg_prompt)
        
        # Process image if provided
        img = None
        if image_data:
            image_bytes = base64.b64decode(image_data)
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        size_tuple = SIZE_CONFIGS.get(size, SIZE_CONFIGS["1280*704"])
        max_area = MAX_AREA_CONFIGS.get(size, MAX_AREA_CONFIGS["1280*704"])
        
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
        
        # Read video and encode to base64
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
        logger.error(f"Error in text-image-to-video: {str(e)}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}


def process_speech_to_video(job: Dict[str, Any]) -> Dict[str, Any]:
    """Process speech-to-video generation job"""
    try:
        input_data = job.get("input", {})
        task = input_data.get("task", "s2v-14B")
        model = load_model(task)
        cfg = WAN_CONFIGS[task]
        
        prompt = input_data["prompt"]
        image_data = input_data["image"]  # Base64 encoded image
        audio_data = input_data.get("audio")  # Optional base64 encoded audio
        size = input_data.get("size", "1024*704")
        sampling_steps = input_data.get("sampling_steps", cfg.sample_steps)
        guide_scale = input_data.get("guide_scale", cfg.sample_guide_scale)
        if isinstance(guide_scale, tuple):
            guide_scale = guide_scale[0]
        seed = input_data.get("seed", -1)
        sample_solver = input_data.get("sample_solver", "unipc")
        num_clip = input_data.get("num_clip")
        infer_frames = input_data.get("infer_frames", 80)
        start_from_ref = input_data.get("start_from_ref", False)
        enable_tts = input_data.get("enable_tts", False)
        tts_prompt_text = input_data.get("tts_prompt_text")
        tts_text = input_data.get("tts_text")
        
        # Decode image
        image_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Save image temporarily
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_img:
            img.save(tmp_img.name)
            image_path = tmp_img.name
        
        # Process audio if provided
        audio_path = None
        if audio_data:
            audio_bytes = base64.b64decode(audio_data)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
                tmp_audio.write(audio_bytes)
                audio_path = tmp_audio.name
        
        max_area = MAX_AREA_CONFIGS.get(size, MAX_AREA_CONFIGS["1024*704"])
        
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
        
        # Read video and encode to base64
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
        logger.error(f"Error in speech-to-video: {str(e)}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main handler function for RunPod Serverless
    
    Expected job format:
    {
        "input": {
            "task_type": "text-to-video" | "image-to-video" | "text-image-to-video" | "speech-to-video",
            "task": "t2v-A14B" | "i2v-A14B" | "ti2v-5B" | "s2v-14B",
            "prompt": "text prompt",
            "image": "base64 encoded image (optional for some tasks)",
            "audio": "base64 encoded audio (for speech-to-video)",
            "size": "1280*720",
            "frame_num": 81,
            "sampling_steps": 40,
            "guide_scale": 5.0,
            "seed": -1,
            "sample_solver": "unipc",
            ...
        }
    }
    """
    try:
        input_data = job.get("input", {})
        task_type = input_data.get("task_type", "text-to-video")
        
        logger.info(f"Processing job with task_type: {task_type}")
        
        if task_type == "text-to-video":
            return process_text_to_video(job)
        elif task_type == "image-to-video":
            return process_image_to_video(job)
        elif task_type == "text-image-to-video":
            return process_text_image_to_video(job)
        elif task_type == "speech-to-video":
            return process_speech_to_video(job)
        else:
            return {
                "status": "error",
                "error": f"Unsupported task_type: {task_type}"
            }
    except Exception as e:
        logger.error(f"Error in handler: {str(e)}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}


# RunPod Serverless entry point
if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

