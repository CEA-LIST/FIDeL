# FIDeL (ICRA 2026): scores of the released data against Table I of the paper.
#   docker build -t fidel .
#   docker run --rm -v "$PWD/work:/work" fidel                                   # soldering_2, ResNet18 on the CPU
#   docker run --rm --gpus all -v "$PWD/work:/work" fidel                        # soldering_2, both encoders, about 10 min
#   docker run --rm --gpus all -e BOTFAILS=1 -v "$PWD/work:/work" fidel          # and the 10 BotFails tasks, about 2 h
# The host folder must be writable by uid 1000. Without a GPU only ResNet18 is run.
# docker/patches/small_fixes.patch and docker/shims are explained in docker/REPLICATION_LOG.md.
# The authors' own pipeline: append  python main.py --task_name soldering_2_anomaly  with data/ mounted on /opt/FIDeL/data
FROM python:3.10-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends unzip libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --retries 10 torch==2.5.1+cu118 torchvision==0.20.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
COPY docker/requirements.lock.txt /opt/requirements.lock.txt
RUN pip install --no-cache-dir --retries 10 -r /opt/requirements.lock.txt
COPY . /opt/FIDeL
RUN apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/* && patch -d /opt/FIDeL/src -p1 < /opt/FIDeL/docker/patches/small_fixes.patch
ENV PYTHONPATH=/opt/FIDeL/docker/shims HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=/work/cache/hf TORCH_HOME=/work/cache/torch
RUN useradd -m demo && mkdir -p /work && chown -R demo /work /opt/FIDeL
USER demo
WORKDIR /opt/FIDeL/src
CMD ["bash", "/opt/FIDeL/docker/run_demo.sh"]
