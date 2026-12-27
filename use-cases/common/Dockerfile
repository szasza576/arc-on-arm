# Video pipeline for the Particle Tachyon. The model runs in the Azure ML endpoint, so no NPU library is needed here.
FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
COPY edge_video/ /app/edge_video/

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# The compose file adds the group of the video devices
USER 1000:1000
ENTRYPOINT ["python", "-m", "edge_video"]
CMD []
