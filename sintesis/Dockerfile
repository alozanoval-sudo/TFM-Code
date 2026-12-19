FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# The original inference and fusion modules are installed as a dependency.
RUN pip install --no-cache-dir \
    'git+https://github.com/Jinwei1209/msrepaint.git@49fb7eab748a26f2f17fc761e08ccdd96caf1dcc' \
    'numpy==1.26.4' 'scipy==1.11.4' 'nibabel==5.3.2'

ENV PYTHONUNBUFFERED=1
WORKDIR /workspace
ENTRYPOINT ["python"]
