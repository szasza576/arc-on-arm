# Video pipeline for the Particle Tachyon. Built on the AzureML NPU image, which has the FastRPC and QNN libraries,
# see azureml/arm-yolo-env-qnn. Build it on the board.
ARG BASE_IMAGE=localhost:5000/arm-yolo-env-qnn:1
FROM ${BASE_IMAGE}

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY edge_video/ /app/edge_video/

# The base image starts the AzureML server, it is not needed here.
# Runs as root because /dev/fastrpc-cdsp is accessible only for root on the board.
ENTRYPOINT ["python", "-m", "edge_video"]
CMD []
