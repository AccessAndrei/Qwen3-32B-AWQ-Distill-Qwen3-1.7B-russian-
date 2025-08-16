# Quick start

## 1. Native environment (pip)

```bash
# install minimal deps (CUDA12.4 wheels)
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers tokenizers trl datasets accelerate peft safetensors \
                       flash-attn bitsandbytes autoawq clearml evaluate

# launch training 
python -m gkd.train \
    --dataset <dataset_id_or_path> \
    --student_model <student_id_or_path> \
    --teacher_model <teacher_id_or_path> \
    --output_dir ./outputs
```

## 2. Docker (recommended)

```bash
# build image (run from repo root where Dockerfile resides)
docker build -t gkd .

# start container on GPU with 64GB shared memory
docker run --gpus all -it --shm-size 64g gkd-qwen \
    python -m myproject.train_v2 \
        --dataset <dataset_id_or_path> \
        --student_model <student_id_or_path> \
        --teacher_model <teacher_id_or_path> \
        --output_dir /workspace/outputs
```

## [HF-link](https://huggingface.co/AccessAndrei/Qwen3-32B-AWQ-Distill-Qwen3-1.7B-ru)

