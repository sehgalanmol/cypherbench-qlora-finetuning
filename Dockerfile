FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app

ENV ADAPTER_REPO=anmolsehgal/cypherbench-qwen2.5-1.5b-qlora \
    BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct \
    ADAPTER_SUBFOLDER=adapter \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi>=0.111.0 \
    pydantic>=2.0 \
    uvicorn>=0.30.0 \
    transformers \
    peft \
    bitsandbytes \
    accelerate \
    sentencepiece \
    protobuf

COPY fastapi/ ./fastapi/

EXPOSE 8000

CMD ["uvicorn", "fastapi.main:app", "--host", "0.0.0.0", "--port", "8000"]
