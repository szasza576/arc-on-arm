# AzureML inference environment for the Qualcomm NPU (ONNX Runtime + QNN Execution Provider).
# Tested on Particle Tachyon (QCM6490, Hexagon HTP v68). Build it on the ARM board.
#
# The container needs these from the host, the NPU device plugin (base-infra/qnn-device-plugin.yaml) provides them:
#   /dev/fastrpc-cdsp        channel to the NPU
#   /usr/lib/dsp (ro)        DSP firmware files of the board
#
# AzureML always starts the container with "runsvdir /var/runit", hence azmlinfsrv has to be a runit service.

########## Stage 1: FastRPC library (libcdsprpc.so) ##########
FROM ubuntu:24.04 AS fastrpc-build

ARG FASTRPC_VERSION=v1.0.9

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates git build-essential autoconf automake libtool pkg-config \
        libyaml-dev libbsd-dev && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${FASTRPC_VERSION} https://github.com/quic/fastrpc.git /src/fastrpc
WORKDIR /src/fastrpc
RUN ./gitcompile --prefix=/opt/fastrpc && \
    make install && \
    rm -f /opt/fastrpc/lib/*.la

########## Stage 2: inference image ##########
FROM ubuntu:24.04

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv runit libyaml-0-2 libbsd0 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=fastrpc-build /opt/fastrpc/lib/ /usr/lib/
RUN ldconfig

ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/
RUN python3 -m venv /opt/venv && \
    pip install --no-cache-dir -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

# The NPU side libraries are in the onnxruntime-qnn package. FastRPC finds them via ADSP_LIBRARY_PATH.
RUN ln -s "$(python -c 'import onnxruntime_qnn, os; print(os.path.dirname(onnxruntime_qnn.__file__))')" /opt/qnn-libs
ENV ADSP_LIBRARY_PATH="/opt/qnn-libs;/usr/lib/dsp/cdsp;/usr/lib/dsp" \
    LD_LIBRARY_PATH=/opt/qnn-libs

# AzureML mounts the model and the scoring script, and sets AML_APP_ROOT, AZUREML_ENTRY_SCRIPT and AZUREML_MODEL_DIR.
# Runs as root because /dev/fastrpc-cdsp is accessible only for root on the board.
RUN mkdir -p /var/azureml-app
COPY --chmod=755 <<"EOT" /var/runit/azmlinfsrv/run
#!/bin/bash
exec 2>&1
cd "${AML_APP_ROOT:-/var/azureml-app}"
exec azmlinfsrv --entry_script "${AZUREML_ENTRY_SCRIPT:-main.py}" --port 5001
EOT

EXPOSE 5001
CMD ["runsvdir", "/var/runit"]
