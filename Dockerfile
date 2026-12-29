# syntax=docker/dockerfile:1.7

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04@sha256:24c8e3581ea6330038b0d374920721983312627f8adbfcf390bdb4b399d280ed AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV MAX_JOBS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        libnuma1 \
        python3 \
        python3-dev \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv

ENV PATH=/opt/venv/bin:${PATH}

RUN pip install --upgrade \
        pip \
        setuptools \
        wheel \
        packaging \
        ninja

RUN pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        "torch==2.9.1" \
        "torchvision==0.24.1"

COPY requirements-service.txt /tmp/requirements-service.txt
COPY service/verify_sgl_kernel.py /tmp/verify_sgl_kernel.py

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements-service.txt \
    && pip check \
    && python /tmp/verify_sgl_kernel.py --require-cuobjdump


# Keep the CUDA development toolchain for JIT compilation during warmup.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04@sha256:24c8e3581ea6330038b0d374920721983312627f8adbfcf390bdb4b399d280ed

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        python3 \
        python3-dev \
        libgomp1 \
        libnuma1 \
        libstdc++6 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --link service/verify_model.py /tmp/verify_model.py
COPY --link model/ /opt/model/
RUN python3 /tmp/verify_model.py /opt/model

COPY --link --from=builder /opt/venv /opt/venv
COPY --link service/ /opt/service/

RUN /opt/venv/bin/python /opt/service/verify_runtime.py /opt/model \
    && /opt/venv/bin/python -c "import importlib.metadata as m; import torch, transformers, tokenizers, sglang, fla; print('runtime imports: OK'); print('torch=', torch.__version__, 'cuda=', torch.version.cuda, 'transformers=', transformers.__version__, 'tokenizers=', tokenizers.__version__, 'sglang=', sglang.__version__, 'sglang-kernel=', m.version('sglang-kernel'), 'fla=', fla.__version__)" \
    && /usr/local/cuda/bin/nvcc --version \
    && printf '%s\n' '__global__ void smoke() {}' > /tmp/nvcc-smoke.cu \
    && /usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_89 -c /tmp/nvcc-smoke.cu -o /tmp/nvcc-smoke.o \
    && rm -f /tmp/nvcc-smoke.cu /tmp/nvcc-smoke.o \
    && chmod 0755 /opt/service/entrypoint.sh

ENV PATH=/opt/venv/bin:${PATH}
ENV PYTHONPATH=/opt
ENV CC=/usr/bin/gcc
ENV CXX=/usr/bin/g++
ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PATH=/usr/local/cuda
ENV CUDACXX=/usr/local/cuda/bin/nvcc
ENV MAX_JOBS=2
ENV PYTHONUNBUFFERED=1
ENV TOKENIZERS_PARALLELISM=false
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV MODEL_DIR=/opt/model
ENV SGLANG_URL=http://127.0.0.1:30000
ENV SGLANG_PORT=30000
ENV SYSTEMONE_HOST=0.0.0.0
ENV SYSTEMONE_PORT=8011
ENV MODEL_NAME=lingdt-decision-fast-1.0
ENV MODEL_RELEASE_DATE=2026-12-08
ENV MAX_INPUT_TOKENS=16384
ENV MAX_QUESTIONS=128
ENV SGLANG_ATTENTION_BACKEND=torch_native
# Override at runtime to leave more memory for activations if needed.
ENV SGLANG_MEM_FRACTION_STATIC=0.85

WORKDIR /opt

EXPOSE 8011
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=46m --retries=3 \
    CMD /opt/venv/bin/python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('SYSTEMONE_PORT', '8011') + '/health', timeout=4).read()"

ENTRYPOINT ["/opt/service/entrypoint.sh"]
