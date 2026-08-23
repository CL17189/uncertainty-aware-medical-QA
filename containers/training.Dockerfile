FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAGEMAKER_PROGRAM=scripts/sagemaker_train.py \
    SAGEMAKER_SUBMIT_DIRECTORY=/opt/program

WORKDIR /opt/program
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir ".[ml]" "sagemaker-training>=4.8"

ENTRYPOINT ["train"]
