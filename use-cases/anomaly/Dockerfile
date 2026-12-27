# Anomaly app: the common video pipeline, the LEGO belt and the web page. The model runs in the Azure ML endpoint.
# The "common" build context is ../common, see the compose file.
FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=common requirements.txt /app/common-requirements.txt
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r common-requirements.txt -r requirements.txt
COPY --from=common edge_video/ /app/edge_video/
COPY --from=common legohat.py /app/
COPY anomaly_app/ /app/anomaly_app/

# buildhat resets the HAT through gpiozero if the firmware differs, mock pins don't touch the GPIOs of the Tachyon
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GPIOZERO_PIN_FACTORY=mock
# The compose file adds the groups of the video and serial devices
USER 1000:1000
ENTRYPOINT ["python", "-m", "anomaly_app"]
