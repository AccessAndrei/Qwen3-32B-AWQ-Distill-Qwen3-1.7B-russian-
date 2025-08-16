FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/home/jupyter/.cache/huggingface

RUN useradd -ms /bin/bash --uid 1000 jupyter \
 && apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3.10-distutils \
        curl git build-essential ninja-build cmake \
 && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.10 /usr/local/bin/python3 \
 && curl -sS https://bootstrap.pypa.io/get-pip.py | python3

RUN python3 -m pip install --no-cache-dir --upgrade pip \
 && python3 -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.5.1+cu124 \
        torchvision==0.20.1+cu124 \
        torchaudio==2.5.1+cu124

RUN python3 -m pip install --no-cache-dir \
        transformers==4.52.4 \
        tokenizers==0.21.1 \
        trl==0.19.1 \
        datasets==3.6.0 \
        accelerate>=1.9.0 \
        peft>=0.16.0 \
        safetensors>=0.5.3

RUN python3 -m pip install --no-cache-dir \
        flash-attn==2.8.1 \
        bitsandbytes==0.46.1 \
        autoawq==0.2.9 \
        pandas==2.2.2 matplotlib==3.9.1.post1 scipy==1.14.0 cffi==1.17.1
