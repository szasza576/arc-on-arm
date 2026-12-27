# ONNX Runtime + Qualcomm QNN Execution Provider image for the Particle Tachyon
# (Qualcomm QCM6490, Hexagon HTP v68 NPU). Build natively on the device (linux/arm64).
#
# Run requirements (the device plugin provides the first two in Kubernetes):
#   --device /dev/fastrpc-cdsp          FastRPC channel to the compute DSP (the NPU)
#   -v /usr/lib/dsp:/usr/lib/dsp:ro     DSP-side fastrpc shell from the board firmware
#   ADSP_LIBRARY_PATH (set below)       where FastRPC finds the HTP skel + the shell

ARG UBUNTU_VERSION=24.04

########## Stage 1: build the FastRPC user-space library (libcdsprpc.so) ##########
FROM ubuntu:${UBUNTU_VERSION} AS fastrpc-build

ARG FASTRPC_VERSION=v1.0.9

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates git build-essential autoconf automake libtool pkg-config \
      libyaml-dev libbsd-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch ${FASTRPC_VERSION} https://github.com/quic/fastrpc.git
WORKDIR /src/fastrpc
RUN ./gitcompile --prefix=/opt/fastrpc \
 && make install \
 && rm -f /opt/fastrpc/lib/*.la

########## Stage 2: runtime ##########
FROM ubuntu:${UBUNTU_VERSION}

ARG ORT_VERSION=1.24.2
ARG ORT_QNN_VERSION=2.8.0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates python3 python3-venv libyaml-0-2 libbsd0 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=fastrpc-build /opt/fastrpc/lib/ /usr/lib/
COPY --from=fastrpc-build /opt/fastrpc/bin/ /usr/local/bin/

# onnx is only needed to generate the test model in npu_test.py.
RUN ldconfig \
 && python3 -m venv ${VIRTUAL_ENV} \
 && pip install --no-cache-dir \
      "onnxruntime==${ORT_VERSION}" "onnxruntime-qnn==${ORT_QNN_VERSION}" \
      "numpy==2.5.5" "onnx==1.23.2"

# The HTP skel libraries (libQnnHtpV68Skel.so, ...) ship inside the onnxruntime-qnn wheel.
# FastRPC loads them onto the DSP from ADSP_LIBRARY_PATH; /usr/lib/dsp/cdsp holds the
# fastrpc_shell_3 from the host firmware (bind-mounted at run time).
RUN ln -s "$(python -c 'import onnxruntime_qnn, os; print(os.path.dirname(onnxruntime_qnn.__file__))')" /opt/qnn-libs
ENV ADSP_LIBRARY_PATH="/opt/qnn-libs;/usr/lib/dsp/cdsp;/usr/lib/dsp" \
    LD_LIBRARY_PATH=/opt/qnn-libs

WORKDIR /app
COPY npu_test.py /app/

CMD ["python", "/app/npu_test.py"]
