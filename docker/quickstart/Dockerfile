# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04@sha256:517da2300c184c9999ec203c2665244bdebd3578d12fcc7065e83667932643d9

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3-pip openjdk-8-jre-headless \
    xvfb mesa-utils libegl1 libgl1-mesa-dri libglu1-mesa xauth \
    x11vnc novnc websockify openbox xterm ffmpeg tini ca-certificates \
    fonts-dejavu-core libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /opt/MineStudio
COPY docker/quickstart/requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install pip==25.0.1 setuptools==80.9.0 wheel \
    && pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r /tmp/requirements.lock.txt
COPY . /opt/MineStudio
RUN pip install --no-deps --no-build-isolation -e . && pip check

ENV QUICKSTART_DATA=/datah \
    MINESTUDIO_DIR=/datah/assets \
    MODEL_ROOT=/models \
    VPT_VARIANT=3x \
    HF_HOME=/models/huggingface \
    DISPLAY=:99 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    OMP_NUM_THREADS=4 \
    LP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 6080
ENTRYPOINT ["/usr/bin/tini", "--", "bash", "/opt/MineStudio/docker/quickstart/entrypoint.sh"]
CMD ["demo"]
