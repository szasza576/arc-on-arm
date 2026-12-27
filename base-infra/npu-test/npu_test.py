"""NPU smoke test: run a small generated uint8 QDQ convolution model on the CPU and on the Hexagon NPU.

The CPU fallback is disabled for the NPU session, so the script fails if any node cannot run on the NPU.
"""

import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import onnxruntime_qnn as qnn
from onnx import TensorProto, helper, numpy_helper

SHAPE = [1, 32, 160, 160]
LAYERS = 8
RUNS = 20
MAX_DIFF = 0.05  # on an output range of 0..1


def build_model() -> bytes:
    """A chain of 3x3 convolutions in QDQ format. The HTP v68 runs only static-shape quantized graphs."""
    rng = np.random.default_rng(0)
    channels = SHAPE[1]
    init = [
        numpy_helper.from_array(np.float32(1 / 255), "scale"),
        numpy_helper.from_array(np.uint8(0), "zero"),
        numpy_helper.from_array(np.float32(1 / (255 * channels * 9)), "w_scale"),
        numpy_helper.from_array(np.uint8(0), "w_zero"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "scale", "zero"], ["q0"]),
        helper.make_node("DequantizeLinear", ["q0", "scale", "zero"], ["x0"]),
    ]
    for i in range(LAYERS):
        weights = rng.integers(200, 256, (channels, channels, 3, 3), dtype=np.uint8)
        init.append(numpy_helper.from_array(weights, f"w{i}"))
        nodes += [
            helper.make_node("DequantizeLinear", [f"w{i}", "w_scale", "w_zero"], [f"wf{i}"]),
            helper.make_node("Conv", [f"x{i}", f"wf{i}"], [f"c{i}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("QuantizeLinear", [f"c{i}", "scale", "zero"], [f"q{i + 1}"]),
            helper.make_node(
                "DequantizeLinear",
                [f"q{i + 1}", "scale", "zero"],
                ["output" if i == LAYERS - 1 else f"x{i + 1}"],
            ),
        ]
    graph = helper.make_graph(
        nodes,
        "npu-test",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, SHAPE)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, SHAPE)],
        init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def npu_session(model: bytes) -> ort.InferenceSession:
    ort.register_execution_provider_library(qnn.get_ep_name(), qnn.get_library_path())
    devices = [d for d in ort.get_ep_devices() if d.ep_name == qnn.get_ep_name()]
    if not devices:
        raise SystemExit("FAILED: no QNN device found")
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_provider_for_devices(
        devices, {"backend_path": qnn.get_qnn_htp_path(), "htp_performance_mode": "burst"}
    )
    return ort.InferenceSession(model, sess_options=options)


def run(name: str, session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    times = []
    for _ in range(RUNS + 1):
        start = time.perf_counter()
        out = session.run(None, {"input": x})[0]
        times.append((time.perf_counter() - start) * 1000)
    print(f"{name}: median {statistics.median(times[1:]):.1f} ms ({RUNS} runs)")
    return out


def main() -> None:
    model = build_model()
    x = np.random.default_rng(1).random(SHAPE, dtype=np.float32)
    cpu = run("CPU", ort.InferenceSession(model, providers=["CPUExecutionProvider"]), x)
    npu = run("NPU", npu_session(model), x)
    diff = float(np.abs(cpu - npu).max())
    print(f"output range: {cpu.min():.3f}..{cpu.max():.3f}, max CPU/NPU difference: {diff:.4f}")
    if cpu.max() < 0.1 or diff > MAX_DIFF:
        raise SystemExit("FAILED: the NPU result differs from the CPU result")
    print("OK: the model ran on the NPU")


if __name__ == "__main__":
    main()
