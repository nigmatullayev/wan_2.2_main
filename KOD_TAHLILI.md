# Wan2.2 Kod Tahlili (Code Analysis)

## 📋 Loyiha Umumiy Ma'lumoti

**Wan2.2** - bu video generatsiya qilish uchun ishlatiladigan katta miqyosdagi AI modeli. Loyiha Alibaba tomonidan ishlab chiqilgan va ochiq manba sifatida taqdim etilgan.

### Asosiy Xususiyatlar:
- **Text-to-Video (T2V)**: Matndan videoga generatsiya
- **Image-to-Video (I2V)**: Rasmdan videoga generatsiya  
- **Text-Image-to-Video (TI2V)**: Matn + rasmdan videoga generatsiya
- **Speech-to-Video (S2V)**: Audiodan videoga generatsiya
- **Animate**: Personaj animatsiyasi va almashtirish

---

## 🏗️ Arxitektura

### 1. MoE (Mixture of Experts) Arxitekturasi

**Asosiy g'oya**: Ikki ekspert modelidan foydalanish:
- **High-Noise Expert**: Dastlabki bosqichlarda (yuqori shovqin) - umumiy kompozitsiyani shakllantiradi
- **Low-Noise Expert**: Keyingi bosqichlarda (past shovqin) - videoning detallarini yaxshilaydi

**Implementatsiya** (`wan/text2video.py`):
```python
# Boundary nuqtasi: 0.875 (config da belgilanadi)
boundary = self.boundary * self.num_train_timesteps

# Timestep ga qarab model tanlanadi
if t.item() >= boundary:
    required_model_name = 'high_noise_model'
else:
    required_model_name = 'low_noise_model'
```

**Foyda**: 
- Jami 27B parametr (14B + 14B)
- Har bir bosqichda faqat 14B parametr ishlatiladi
- GPU xotirasi va hisoblash xarajatlari o'zgarmaydi

### 2. Model Komponentlari

#### a) WanModel (`wan/modules/model.py`)
- **Patch Embedding**: Video framelarni patchlarga ajratadi
- **Text Embedding**: T5 encoder dan kelgan matn embeddinglarini qayta ishlaydi
- **Time Embedding**: Timestep ma'lumotlarini kodlaydi
- **Attention Blocks**: 40 ta transformer blok (A14B modelida)
- **Head**: Natijani chiqaradi

#### b) T5 Encoder (`wan/modules/t5.py`)
- **Model**: UMT5-XXL (512 token uzunligi)
- **Vazifa**: Matnni embeddinglarga aylantiradi
- **Dtype**: bfloat16

#### c) VAE (Variational Autoencoder) (`wan/modules/vae2_1.py`, `vae2_2.py`)
- **Vae2.1**: 4×8×8 siqish nisbati
- **Vae2.2**: 4×16×16 siqish nisbati (TI2V-5B uchun)
- **Vazifa**: Videolarni latent spacega va orqaga aylantiradi

---

## 📁 Kod Strukturasi

### Asosiy Fayllar:

```
Wan2.2-main/
├── generate.py              # Asosiy CLI script
├── wan/
│   ├── __init__.py          # Modul eksportlari
│   ├── text2video.py        # T2V pipeline
│   ├── image2video.py       # I2V pipeline
│   ├── textimage2video.py   # TI2V pipeline
│   ├── speech2video.py      # S2V pipeline
│   ├── animate.py           # Animate pipeline
│   ├── configs/             # Model konfiguratsiyalari
│   ├── modules/             # Model komponentlari
│   ├── distributed/         # Distributed training/inference
│   └── utils/               # Yordamchi funksiyalar
```

### Modullar:

#### 1. **wan/modules/model.py**
- `WanModel`: Asosiy transformer modeli
- `WanAttentionBlock`: Self-attention va cross-attention bloklari
- `WanRMSNorm`: RMS normalization
- `Head`: Output head moduli

**Asosiy funksiyalar**:
- `forward()`: Model forward pass
- Rotary Position Embedding (RoPE) ishlatiladi
- Flash Attention 2/3 qo'llab-quvvatlanadi

#### 2. **wan/modules/attention.py**
- `flash_attention()`: Optimallashtirilgan attention hisoblash
- Flash Attention 2 va 3 versiyalarini qo'llab-quvvatlaydi
- GPU xotirasini tejaydi

#### 3. **wan/modules/s2v/** (Speech-to-Video)
- `audio_encoder.py`: Audio signalni kodlaydi
- `model_s2v.py`: S2V uchun maxsus model
- `motioner.py`: Motion encoding moduli
- `audio_utils.py`: Audio processing yordamchilari

#### 4. **wan/modules/animate/** (Character Animation)
- `model_animate.py`: Animate modeli
- `motion_encoder.py`: Motion encoding
- `clip.py`: CLIP model integratsiyasi
- `preprocess/`: Video preprocessing (pose detection, segmentation)

#### 5. **wan/distributed/**
- `fsdp.py`: Fully Sharded Data Parallel (FSDP)
- `sequence_parallel.py`: Sequence parallelism (Ulysses)
- `ulysses.py`: DeepSpeed Ulysses implementatsiyasi
- `util.py`: Distributed utility funksiyalar

---

## 🔧 Asosiy Funksiyalar

### 1. Video Generatsiya Jarayoni

**Text-to-Video** (`wan/text2video.py::WanT2V.generate()`):

```python
1. Prompt ni T5 encoder orqali embedding ga aylantirish
2. Noise yaratish (latent space da)
3. Diffusion process:
   - Har bir timestep uchun:
     - Boundary ga qarab high/low noise model tanlash
     - Classifier-free guidance qo'llash
     - Noise prediction
     - Denoising step
4. VAE decoder orqali videoga aylantirish
```

**Parametrlar**:
- `sampling_steps`: 40 (default)
- `guide_scale`: (3.0, 4.0) - low noise, high noise
- `boundary`: 0.875 - MoE switching point
- `sample_solver`: 'unipc' yoki 'dpm++'

### 2. Model Offloading

**Xotira tejalishi** (`_prepare_model_for_timestep()`):
- Faqat kerakli model GPU da
- Boshqa model CPU ga offload qilinadi
- GPU xotirasi tejaydi

### 3. Distributed Inference

**FSDP (Fully Sharded Data Parallel)**:
- Model parametrlarini GPU lar orasida taqsimlash
- Har bir GPU faqat o'z qismini saqlaydi

**Sequence Parallelism (Ulysses)**:
- Attention operatsiyalarini parallel qilish
- Uzun sequence lar uchun samarali

---

## 🎯 Konfiguratsiya

### Model Konfiguratsiyalari (`wan/configs/`):

**T2V-A14B**:
- `dim`: 5120 (embedding dimension)
- `ffn_dim`: 13824 (FFN dimension)
- `num_heads`: 40
- `num_layers`: 40
- `patch_size`: (1, 2, 2)
- `vae_stride`: (4, 8, 8)

**TI2V-5B**:
- Kichikroq model (5B parametr)
- Vae2.2 ishlatadi (yuqori siqish)
- 720P@24fps qo'llab-quvvatlaydi

---

## 🚀 Inference Optimallashtirish

### 1. Memory Optimallashtirish:
- `--offload_model`: Modelni CPU ga offload qilish
- `--convert_model_dtype`: Parametr dtype ni o'zgartirish
- `--t5_cpu`: T5 ni CPU da saqlash

### 2. Distributed Inference:
- `--dit_fsdp`: DiT modelni FSDP bilan sharding
- `--t5_fsdp`: T5 modelni FSDP bilan sharding
- `--ulysses_size`: Sequence parallelism o'lchami

### 3. Sampling Optimallashtirish:
- `sample_solver`: 'unipc' (tezroq) yoki 'dpm++'
- `sampling_steps`: Kamroq step = tezroq, lekin pastroq sifat

---

## 📊 Data Flow

### Text-to-Video:
```
Text Prompt 
  → T5 Encoder 
  → Text Embedding 
  → WanModel (High/Low Noise Expert)
  → Latent Video 
  → VAE Decoder 
  → RGB Video
```

### Image-to-Video:
```
Image + Text Prompt
  → Image Preprocessing
  → T5 Encoder (Text)
  → WanModel (Image + Text conditioning)
  → Latent Video
  → VAE Decoder
  → RGB Video
```

### Speech-to-Video:
```
Audio + Image + Text
  → Audio Encoder
  → Motion Encoder
  → T5 Encoder (Text)
  → WanModel_S2V (Audio + Motion + Text)
  → Latent Video
  → VAE Decoder
  → RGB Video
```

---

## 🔍 Muhim Kod Qismlari

### 1. MoE Model Tanlash:
```python
def _prepare_model_for_timestep(self, t, boundary, offload_model):
    if t.item() >= boundary:
        required_model_name = 'high_noise_model'
        offload_model_name = 'low_noise_model'
    else:
        required_model_name = 'low_noise_model'
        offload_model_name = 'high_noise_model'
    # Model offloading logic
    return getattr(self, required_model_name)
```

### 2. Classifier-Free Guidance:
```python
noise_pred_cond = model(latent_model_input, t=timestep, **arg_c)[0]
noise_pred_uncond = model(latent_model_input, t=timestep, **arg_null)[0]
noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
```

### 3. Rotary Position Embedding:
```python
def rope_apply(x, grid_sizes, freqs):
    # 3D RoPE: Frame, Height, Width uchun
    # Temporal va spatial pozitsiyalarni kodlaydi
```

---

## 🛠️ Texnik Detallar

### 1. Attention Mechanism:
- **Flash Attention 2/3**: Tez va xotira-samarali
- **Sliding Window**: Local attention qo'llab-quvvatlanadi
- **Multi-head Attention**: 40 head (A14B da)

### 2. Normalization:
- **RMSNorm**: LayerNorm o'rniga (tezroq)
- **QK Normalization**: Query/Key normalization

### 3. Activation Functions:
- **GELU**: Text embedding da
- **SiLU**: Time embedding da

### 4. Optimization:
- **Mixed Precision**: bfloat16 ishlatiladi
- **Gradient Checkpointing**: Training da
- **Model Sharding**: Inference da

---

## 📈 Performance

### GPU Talablari:
- **Single GPU**: 80GB VRAM (A14B), 24GB VRAM (5B)
- **Multi-GPU**: 8×GPU (FSDP + Ulysses)
- **Consumer GPU**: RTX 4090 (5B model uchun)

### Generatsiya Vaqti:
- **720P@24fps**: ~9 daqiqa (5B, single GPU)
- **480P@16fps**: Tezroq

---

## 🔐 Xavfsizlik va Litsenziya

- **Litsenziya**: Apache 2.0
- **Foydalanish**: Qonuniy maqsadlar uchun
- **Cheklovlar**: Zararli kontent yaratish taqiqlangan

---

## 🎓 Xulosa

Wan2.2 - bu kuchli va samarali video generatsiya modeli bo'lib, quyidagi xususiyatlarga ega:

1. **MoE Arxitekturasi**: Katta model hajmi, lekin samarali inference
2. **Ko'p vazifalar**: T2V, I2V, TI2V, S2V, Animate
3. **Optimallashtirish**: Memory efficient, distributed inference
4. **Yuqori Sifat**: Cinematic-level video generatsiya
5. **Ochiq Manba**: To'liq kod va model weights mavjud

Loyiha yaxshi tuzilgan, modullashtirilgan va kengaytirish uchun qulay.

---

## 📚 Qo'shimcha Ma'lumotlar

- **Paper**: https://arxiv.org/abs/2503.20314
- **GitHub**: https://github.com/Wan-Video/Wan2.2
- **Hugging Face**: https://huggingface.co/Wan-AI/
- **ModelScope**: https://modelscope.cn/organization/Wan-AI
- **Discord**: https://discord.gg/AKNgpMK4Yj

---

**Tayyorlangan**: 2025
**Versiya**: Wan2.2
**Til**: Python 3.10+
**Framework**: PyTorch 2.4+

