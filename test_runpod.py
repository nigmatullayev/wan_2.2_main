#!/usr/bin/env python3
"""
Test script for RunPod Serverless endpoint
"""
import base64
import json
import runpod

# Configuration
RUNPOD_API_KEY = "YOUR_RUNPOD_API_KEY"  # Replace with your RunPod API key
ENDPOINT_ID = "YOUR_ENDPOINT_ID"  # Replace with your endpoint ID


def test_text_to_video():
    """Test text-to-video generation"""
    print("Testing text-to-video generation...")
    
    job_input = {
        "task_type": "text-to-video",
        "task": "t2v-A14B",
        "prompt": "A beautiful sunset over the ocean with waves crashing on the shore",
        "size": "1280*720",
        "frame_num": 81,
        "sampling_steps": 40,
        "guide_scale": 5.0,
        "seed": -1,
        "sample_solver": "unipc",
        "n_prompt": ""
    }
    
    # Submit job
    job = runpod.submit_job(
        endpoint_id=ENDPOINT_ID,
        input=job_input
    )
    
    print(f"Job submitted: {job['id']}")
    
    # Wait for job to complete
    result = runpod.wait_for_job(job["id"])
    
    if result.get("status") == "COMPLETED":
        print("Job completed successfully!")
        output = result.get("output", {})
        if output.get("status") == "success":
            print(f"Video generated: {output.get('format')}, {output.get('frames')} frames, {output.get('fps')} fps")
            # Save video
            video_base64 = output.get("video")
            if video_base64:
                video_bytes = base64.b64decode(video_base64)
                with open("output_video.mp4", "wb") as f:
                    f.write(video_bytes)
                print("Video saved to output_video.mp4")
        else:
            print(f"Error: {output.get('error')}")
    else:
        print(f"Job failed: {result}")


def test_image_to_video(image_path: str):
    """Test image-to-video generation"""
    print(f"Testing image-to-video generation with image: {image_path}")
    
    # Read and encode image
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    
    job_input = {
        "task_type": "image-to-video",
        "task": "i2v-A14B",
        "prompt": "A cat walking on the beach",
        "image": image_base64,
        "size": "1280*720",
        "frame_num": 81,
        "sampling_steps": 40,
        "guide_scale": 5.0,
        "seed": -1,
        "sample_solver": "unipc"
    }
    
    # Submit job
    job = runpod.submit_job(
        endpoint_id=ENDPOINT_ID,
        input=job_input
    )
    
    print(f"Job submitted: {job['id']}")
    
    # Wait for job to complete
    result = runpod.wait_for_job(job["id"])
    
    if result.get("status") == "COMPLETED":
        print("Job completed successfully!")
        output = result.get("output", {})
        if output.get("status") == "success":
            print(f"Video generated: {output.get('format')}, {output.get('frames')} frames, {output.get('fps')} fps")
            # Save video
            video_base64 = output.get("video")
            if video_base64:
                video_bytes = base64.b64decode(video_base64)
                with open("output_video_i2v.mp4", "wb") as f:
                    f.write(video_bytes)
                print("Video saved to output_video_i2v.mp4")
        else:
            print(f"Error: {output.get('error')}")
    else:
        print(f"Job failed: {result}")


def test_text_image_to_video(image_path: str = None):
    """Test text-image-to-video generation"""
    print("Testing text-image-to-video generation...")
    
    job_input = {
        "task_type": "text-image-to-video",
        "task": "ti2v-5B",
        "prompt": "A cat walking on the beach",
        "size": "1280*704",
        "frame_num": 81,
        "sampling_steps": 40,
        "guide_scale": 5.0,
        "seed": -1,
        "sample_solver": "unipc"
    }
    
    # Add image if provided
    if image_path:
        with open(image_path, "rb") as f:
            image_bytes = f.read()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        job_input["image"] = image_base64
    
    # Submit job
    job = runpod.submit_job(
        endpoint_id=ENDPOINT_ID,
        input=job_input
    )
    
    print(f"Job submitted: {job['id']}")
    
    # Wait for job to complete
    result = runpod.wait_for_job(job["id"])
    
    if result.get("status") == "COMPLETED":
        print("Job completed successfully!")
        output = result.get("output", {})
        if output.get("status") == "success":
            print(f"Video generated: {output.get('format')}, {output.get('frames')} frames, {output.get('fps')} fps")
            # Save video
            video_base64 = output.get("video")
            if video_base64:
                video_bytes = base64.b64decode(video_base64)
                with open("output_video_ti2v.mp4", "wb") as f:
                    f.write(video_bytes)
                print("Video saved to output_video_ti2v.mp4")
        else:
            print(f"Error: {output.get('error')}")
    else:
        print(f"Job failed: {result}")


if __name__ == "__main__":
    import sys
    
    # Set API key
    if len(sys.argv) > 1:
        RUNPOD_API_KEY = sys.argv[1]
    if len(sys.argv) > 2:
        ENDPOINT_ID = sys.argv[2]
    
    runpod.api_key = RUNPOD_API_KEY
    
    if not RUNPOD_API_KEY or RUNPOD_API_KEY == "YOUR_RUNPOD_API_KEY":
        print("Error: Please set RUNPOD_API_KEY")
        print("Usage: python test_runpod.py <API_KEY> <ENDPOINT_ID>")
        sys.exit(1)
    
    if not ENDPOINT_ID or ENDPOINT_ID == "YOUR_ENDPOINT_ID":
        print("Error: Please set ENDPOINT_ID")
        print("Usage: python test_runpod.py <API_KEY> <ENDPOINT_ID>")
        sys.exit(1)
    
    # Test text-to-video
    try:
        test_text_to_video()
    except Exception as e:
        print(f"Error testing text-to-video: {e}")
    
    # Test text-image-to-video (without image)
    try:
        test_text_image_to_video()
    except Exception as e:
        print(f"Error testing text-image-to-video: {e}")

