FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline.py config.json ./
ENTRYPOINT ["python", "pipeline.py"]
CMD ["--config", "/app/config.json", "--data", "/data/out.zip", "--output", "/artifacts"]
