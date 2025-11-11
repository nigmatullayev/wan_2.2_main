# Wan2.2 RunPod Serverless Deployment - Summary

## ✅ Yaratilgan Fayllar

### 1. Core Files
- **handler.py** - RunPod Serverless handler (asosiy handler)
- **api_server.py** - FastAPI server (alternativ, agar HTTP API kerak bo'lsa)
- **Dockerfile** - Docker image yaratish uchun
- **requirements_serverless.txt** - RunPod uchun qo'shimcha dependencies

### 2. Configuration Files
- **.dockerignore** - Docker build da e'tiborga olinmasligi kerak bo'lgan fayllar
- **.runpodignore** - RunPod deployment da e'tiborga olinmasligi kerak bo'lgan fayllar

### 3. Scripts
- **deploy_runpod.sh** - Avtomatik deployment script
- **runpod_start.sh** - RunPod container start script
- **test_runpod.py** - Endpoint ni test qilish uchun Python script

### 4. Documentation
- **README_RUNPOD.md** - To'liq deployment qo'llanmasi
- **DEPLOYMENT_SUMMARY.md** - Bu fayl (qisqa summary)

## 🚀 Tez Boshlash

### 1. Model Checkpointlarni Yuklab Olish

```bash
# Hugging Face dan
huggingface-cli download Wan-AI/Wan2.2-T2V-A14B --local-dir ./Wan2.2-T2V-A14B

# Yoki ModelScope dan
modelscope download Wan-AI/Wan2.2-T2V-A14B --local_dir ./Wan2.2-T2V-A14B
```

### 2. Docker Image Build va Push

```bash
# Environment variable ni o'rnating
export DOCKER_USERNAME=yourusername

# Deployment script ni ishga tushiring
./deploy_runpod.sh
```

### 3. RunPod da Template Yaratish

1. RunPod dashboard ga kiring
2. Serverless > New Template
3. Docker image ni kiriting: `yourusername/wan2.2-serverless:latest`
4. Environment variables ni o'rnating:
   - `CHECKPOINT_DIR=/workspace/models`
   - `TASK=t2v-A14B`
   - `OFFLOAD_MODEL=True`
   - `CONVERT_MODEL_DTYPE=True`
   - `T5_CPU=True`

### 4. Endpoint Yaratish

1. Serverless > Endpoints > New Endpoint
2. Template ni tanlang
3. GPU Type: RTX 4090 yoki A100 (80GB)
4. Max Workers: 1-2
5. Idle Timeout: 300s

### 5. Test Qilish

```bash
python test_runpod.py YOUR_API_KEY YOUR_ENDPOINT_ID
```

## 📡 API Usage

### Text-to-Video

```python
import runpod

runpod.api_key = "YOUR_API_KEY"
endpoint_id = "YOUR_ENDPOINT_ID"

job = runpod.submit_job(
    endpoint_id=endpoint_id,
    input={
        "task_type": "text-to-video",
        "task": "t2v-A14B",
        "prompt": "A beautiful sunset over the ocean",
        "size": "1280*720",
        "frame_num": 81,
        "sampling_steps": 40,
        "guide_scale": 5.0,
        "seed": -1,
        "sample_solver": "unipc"
    }
)

result = runpod.wait_for_job(job["id"])
```

### Image-to-Video

```python
import base64

# Image ni base64 ga aylantiring
with open("image.jpg", "rb") as f:
    image_bytes = f.read()
image_base64 = base64.b64encode(image_bytes).decode("utf-8")

job = runpod.submit_job(
    endpoint_id=endpoint_id,
    input={
        "task_type": "image-to-video",
        "task": "i2v-A14B",
        "prompt": "A cat walking on the beach",
        "image": image_base64,
        "size": "1280*720",
        "frame_num": 81,
        "sampling_steps": 40,
        "guide_scale": 5.0
    }
)
```

### Text-Image-to-Video

```python
job = runpod.submit_job(
    endpoint_id=endpoint_id,
    input={
        "task_type": "text-image-to-video",
        "task": "ti2v-5B",
        "prompt": "A cat walking on the beach",
        "image": image_base64,  # Optional
        "size": "1280*704",
        "frame_num": 81,
        "sampling_steps": 40
    }
)
```

### Speech-to-Video

```python
# Audio ni base64 ga aylantiring
with open("audio.wav", "rb") as f:
    audio_bytes = f.read()
audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

job = runpod.submit_job(
    endpoint_id=endpoint_id,
    input={
        "task_type": "speech-to-video",
        "task": "s2v-14B",
        "prompt": "A person talking",
        "image": image_base64,
        "audio": audio_base64,
        "size": "1024*704",
        "sampling_steps": 40,
        "infer_frames": 80
    }
)
```

## 🔧 Configuration

### Environment Variables

- `CHECKPOINT_DIR` - Model checkpointlar joylashgan directory (default: `/workspace/models`)
- `TASK` - Default task (default: `t2v-A14B`)
- `OFFLOAD_MODEL` - Modelni CPU ga offload qilish (default: `True`)
- `CONVERT_MODEL_DTYPE` - Model dtype ni o'zgartirish (default: `True`)
- `T5_CPU` - T5 modelni CPU da saqlash (default: `True`)

### Supported Tasks

- `t2v-A14B` - Text-to-Video (27B, MoE)
- `i2v-A14B` - Image-to-Video (27B, MoE)
- `ti2v-5B` - Text-Image-to-Video (5B)
- `s2v-14B` - Speech-to-Video (14B)
- `animate-14B` - Character Animation (14B)

### Supported Sizes

**T2V-A14B / I2V-A14B:**
- `1280*720`, `720*1280`
- `832*480`, `480*832`

**TI2V-5B:**
- `1280*704`, `704*1280`

**S2V-14B:**
- `1024*704`, `704*1024`
- `1280*720`, `720*1280`
- `832*480`, `480*832`
- `1280*704`, `704*1280`

## 📊 Response Format

### Success Response

```json
{
    "status": "success",
    "video": "base64_encoded_video",
    "format": "mp4",
    "fps": 16,
    "frames": 81,
    "size": "1280*720"
}
```

### Error Response

```json
{
    "status": "error",
    "error": "Error message"
}
```

## 💰 Xarajatlar

- **RTX 4090**: ~$0.29/soat
- **A100 (40GB)**: ~$1.39/soat
- **A100 (80GB)**: ~$2.29/soat

**Tavsiya:**
- 5B model: RTX 4090
- A14B modellar: A100 (80GB)

## 🐛 Troubleshooting

### Model Yuklanmayapti
1. `CHECKPOINT_DIR` ni tekshiring
2. Model checkpointlar to'g'ri joyda ekanligini tekshiring
3. File permissions ni tekshiring

### Out of Memory (OOM)
1. `OFFLOAD_MODEL=True` ni o'rnating
2. `CONVERT_MODEL_DTYPE=True` ni o'rnating
3. `T5_CPU=True` ni o'rnating
4. Kichikroq model ishlatish (5B)

### Video Generatsiya Qilinmayapti
1. Loglarni tekshiring
2. Input parametrlarni tekshiring
3. Model to'g'ri yuklanganligini tekshiring

## 📚 Qo'shimcha Ma'lumotlar

- **README_RUNPOD.md** - To'liq deployment qo'llanmasi
- **RunPod Documentation**: https://docs.runpod.io/
- **Wan2.2 GitHub**: https://github.com/Wan-Video/Wan2.2
- **Wan2.2 Paper**: https://arxiv.org/abs/2503.20314

## 📞 Yordam

Agar muammo bo'lsa:
1. GitHub Issues da savol qoldiring
2. RunPod Discord da yordam so'rang
3. Documentation ni o'qib chiqing

---

**Tayyorlangan**: 2025
**Versiya**: Wan2.2
**Platform**: RunPod Serverless

