# Wan2.2 RunPod Serverless Deployment Guide

Bu qo'llanma Wan2.2 modelini RunPod Serverless platformasiga joylash uchun to'liq ko'rsatma beradi.

## 📋 Talablar

- RunPod account
- GitHub repository
- Model checkpoint fayllari (Hugging Face yoki ModelScope dan yuklab olish)

## 🚀 Deployment Qadamlar

### 1. Model Checkpointlarni Yuklab Olish

Avval model checkpointlarini yuklab oling. Quyidagi modellar mavjud:

- **T2V-A14B**: Text-to-Video (27B parametr, MoE)
- **I2V-A14B**: Image-to-Video (27B parametr, MoE)
- **TI2V-5B**: Text-Image-to-Video (5B parametr)
- **S2V-14B**: Speech-to-Video (14B parametr)
- **Animate-14B**: Character Animation (14B parametr)

**Hugging Face dan yuklash:**
```bash
pip install huggingface_hub[cli]
huggingface-cli download Wan-AI/Wan2.2-T2V-A14B --local-dir ./Wan2.2-T2V-A14B
```

**ModelScope dan yuklash:**
```bash
pip install modelscope
modelscope download Wan-AI/Wan2.2-T2V-A14B --local_dir ./Wan2.2-T2V-A14B
```

### 2. GitHub Repository ga Push Qilish

```bash
git add .
git commit -m "Add RunPod Serverless support"
git push origin main
```

### 3. RunPod Serverless da Template Yaratish

1. RunPod dashboard ga kiring: https://www.runpod.io/
2. **Serverless** bo'limiga o'ting
3. **New Template** tugmasini bosing
4. Quyidagi ma'lumotlarni kiriting:

#### Template Konfiguratsiyasi

**Container Image:**
- Docker Hub username va repository nomi (masalan: `yourusername/wan2.2-serverless:latest`)
- Yoki GitHub Container Registry (ghcr.io)

**Container Disk:**
- Minimum: 100GB (modellar uchun)
- Tavsiya: 200GB+

**Environment Variables:**
```
CHECKPOINT_DIR=/workspace/models
TASK=t2v-A14B
OFFLOAD_MODEL=True
CONVERT_MODEL_DTYPE=True
T5_CPU=True
PORT=8000
HOST=0.0.0.0
```

**Expose HTTP Ports:**
- Port: `8000` (API server uchun)

**Container Registry:**
- Docker Hub yoki GitHub Container Registry credentials

### 4. Docker Image Yaratish va Push Qilish

#### Avtomatik Deployment Script

```bash
# Deployment script ni ishga tushiring
export DOCKER_USERNAME=yourusername
./deploy_runpod.sh
```

Script avtomatik ravishda:
- Docker image build qiladi
- Image ni Docker Hub ga push qiladi
- Keyingi qadamlar haqida ko'rsatma beradi

#### Qo'lda Docker Image Yaratish

**Docker Hub ga Push:**

```bash
# Docker image build qilish
docker build -t yourusername/wan2.2-serverless:latest .

# Docker Hub ga login qilish
docker login

# Image ni push qilish
docker push yourusername/wan2.2-serverless:latest
```

**GitHub Container Registry ga Push:**

```bash
# Docker image build qilish
docker build -t ghcr.io/yourusername/wan2.2-serverless:latest .

# GitHub ga login qilish
echo $GITHUB_TOKEN | docker login ghcr.io -u USERNAME --password-stdin

# Image ni push qilish
docker push ghcr.io/yourusername/wan2.2-serverless:latest
```

### 5. RunPod Endpoint Yaratish

1. RunPod dashboard da **Serverless** > **Endpoints** ga o'ting
2. **New Endpoint** tugmasini bosing
3. Quyidagi ma'lumotlarni kiriting:

**Endpoint Settings:**
- **Name**: `wan2.2-video-generation`
- **Template**: Yuqorida yaratilgan template
- **GPU Type**: 
  - A14B modellar uchun: `RTX 4090` yoki `A100` (80GB)
  - 5B model uchun: `RTX 4090` (24GB)
- **Max Workers**: 1-2 (memory cheklovlari tufayli)
- **Idle Timeout**: 300 seconds
- **Scale Type**: Queue Delay
- **Scale Settings**: 
  - Max Workers: 2
  - Idle Timeout: 300s

### 6. Model Checkpointlarni Mount Qilish

RunPod Serverless da modellarni mount qilish uchun:

1. **Network Volume** yaratish (tavsiya etiladi)
   - RunPod dashboard > **Storage** > **Network Volumes**
   - Yangi volume yaratish
   - Model checkpointlarni volume ga yuklash

2. **Environment Variable** da volume path ni belgilash:
   ```
   CHECKPOINT_DIR=/runpod-volume/models
   ```

Yoki

1. **Container Disk** da modellarni saqlash
   - Template da Container Disk o'lchamini oshirish (200GB+)
   - Model checkpointlarni Docker image ga qo'shish (maslahat berilmaydi, image juda katta bo'ladi)

### 7. Endpoint ni Test Qilish

#### Python Script orqali Test

```bash
# Test script ni ishga tushiring
python test_runpod.py YOUR_RUNPOD_API_KEY YOUR_ENDPOINT_ID
```

#### Qo'lda Test

RunPod dashboard da endpoint ni test qilish:

```python
import runpod
import base64

# RunPod API key ni o'rnating
runpod.api_key = "YOUR_RUNPOD_API_KEY"

# Endpoint ID ni o'rnating
endpoint_id = "YOUR_ENDPOINT_ID"

# Job yuborish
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

# Natijani kutish
result = runpod.wait_for_job(job["id"])
print(result)

# Video ni saqlash
if result.get("status") == "COMPLETED":
    output = result.get("output", {})
    if output.get("status") == "success":
        video_base64 = output.get("video")
        video_bytes = base64.b64decode(video_base64)
        with open("output_video.mp4", "wb") as f:
            f.write(video_bytes)
        print("Video saved to output_video.mp4")
```

## 📡 API Endpoints

RunPod Serverless endpoint quyidagi API endpointlarni qo'llab-quvvatlaydi:

### 1. Text-to-Video

```python
{
    "task_type": "text-to-video",
    "task": "t2v-A14B",
    "prompt": "A beautiful sunset over the ocean",
    "size": "1280*720",
    "frame_num": 81,
    "sampling_steps": 40,
    "guide_scale": 5.0,
    "seed": -1,
    "sample_solver": "unipc",
    "n_prompt": ""
}
```

### 2. Image-to-Video

```python
{
    "task_type": "image-to-video",
    "task": "i2v-A14B",
    "prompt": "A cat walking on the beach",
    "image": "base64_encoded_image",
    "size": "1280*720",
    "frame_num": 81,
    "sampling_steps": 40,
    "guide_scale": 5.0,
    "seed": -1,
    "sample_solver": "unipc"
}
```

### 3. Text-Image-to-Video

```python
{
    "task_type": "text-image-to-video",
    "task": "ti2v-5B",
    "prompt": "A cat walking on the beach",
    "image": "base64_encoded_image",  # Optional
    "size": "1280*704",
    "frame_num": 81,
    "sampling_steps": 40,
    "guide_scale": 5.0,
    "seed": -1,
    "sample_solver": "unipc"
}
```

### 4. Speech-to-Video

```python
{
    "task_type": "speech-to-video",
    "task": "s2v-14B",
    "prompt": "A person talking",
    "image": "base64_encoded_image",
    "audio": "base64_encoded_audio",
    "size": "1024*704",
    "sampling_steps": 40,
    "guide_scale": 5.0,
    "seed": -1,
    "sample_solver": "unipc",
    "num_clip": None,
    "infer_frames": 80,
    "start_from_ref": False,
    "enable_tts": False
}
```

## 🔧 Konfiguratsiya

### Environment Variables

- `CHECKPOINT_DIR`: Model checkpointlar joylashgan directory (default: `/workspace/models`)
- `TASK`: Default task (default: `t2v-A14B`)
- `OFFLOAD_MODEL`: Modelni CPU ga offload qilish (default: `True`)
- `CONVERT_MODEL_DTYPE`: Model dtype ni o'zgartirish (default: `True`)
- `T5_CPU`: T5 modelni CPU da saqlash (default: `True`)
- `PORT`: API server port (default: `8000`)
- `HOST`: API server host (default: `0.0.0.0`)

### Supported Tasks

- `t2v-A14B`: Text-to-Video (A14B, MoE)
- `i2v-A14B`: Image-to-Video (A14B, MoE)
- `ti2v-5B`: Text-Image-to-Video (5B)
- `s2v-14B`: Speech-to-Video (14B)
- `animate-14B`: Character Animation (14B)

### Supported Sizes

**T2V-A14B / I2V-A14B:**
- `1280*720`
- `720*1280`
- `832*480`
- `480*832`

**TI2V-5B:**
- `1280*704`
- `704*1280`

**S2V-14B:**
- `1024*704`
- `704*1024`
- `1280*720`
- `720*1280`
- `832*480`
- `480*832`
- `1280*704`
- `704*1280`

## 💰 Xarajatlar

RunPod Serverless xarajatlari:

- **RTX 4090**: ~$0.29/soat
- **A100 (40GB)**: ~$1.39/soat
- **A100 (80GB)**: ~$2.29/soat

**Tavsiya:**
- 5B model uchun: RTX 4090
- A14B modellar uchun: A100 (80GB)

## 🐛 Troubleshooting

### Model Yuklanmayapti

1. `CHECKPOINT_DIR` environment variable ni tekshiring
2. Model checkpointlar to'g'ri joyda ekanligini tekshiring
3. File permissions ni tekshiring

### Out of Memory (OOM)

1. `OFFLOAD_MODEL=True` ni o'rnating
2. `CONVERT_MODEL_DTYPE=True` ni o'rnating
3. `T5_CPU=True` ni o'rnating
4. Kichikroq model ishlatish (5B o'rniga 14B)

### Video Generatsiya qilinmayapti

1. Loglarni tekshiring
2. Input parametrlarni tekshiring
3. Model to'g'ri yuklanganligini tekshiring

## 📚 Qo'shimcha Ma'lumotlar

- [RunPod Documentation](https://docs.runpod.io/)
- [Wan2.2 GitHub](https://github.com/Wan-Video/Wan2.2)
- [Wan2.2 Paper](https://arxiv.org/abs/2503.20314)

## 📞 Yordam

Agar muammo bo'lsa:
1. GitHub Issues da savol qoldiring
2. RunPod Discord da yordam so'rang
3. Documentation ni o'qib chiqing

---

**Muallif**: Wan Team  
**Versiya**: 2.2.0  
**Sana**: 2025

