"""Build the optional GTX 16-series LuxTTS decoder from verified public weights.

Run from the project root with .venv/bin/python -m call.tools.lux_cuda.
This tool does not read, enroll or synthesize a private speaker.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from call import portrait_cuda as cuda
from call.portrait_tts import MODELS
from call.tools.lux_models import ASSETS
from call.tools.models import hash_file
from onnx import TensorProto, helper, numpy_helper


def dependencies(node):
    """An ONNX If branch can capture inputs from the enclosing graph."""
    names = set(node.input)
    for attribute in node.attribute:
        if attribute.type == onnx.AttributeProto.GRAPH:
            for child in attribute.g.node:
                names.update(dependencies(child))
    return names


def embeddings(graph, nodes):
    """Evaluate only the public time, guidance and position branches at build time."""
    names = [node.output[0] for node in graph.node if node.name.endswith("/time_emb/1/Gemm")]
    names.append(nodes["/fm_decoder/0/encoder_pos/Unsqueeze_35"].output[0])
    used, keep = set(names), []
    for node in reversed(graph.node):
        if used.intersection(node.output):
            keep.append(node)
            used.update(dependencies(node))
    outputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 512] if i < 5 else [1, "frames", 48])
        for i, name in enumerate(names)
    ]
    subgraph = helper.make_graph(
        list(reversed(keep)),
        "embeddings",
        [arg for arg in graph.input if arg.name in used],
        outputs,
        [item for item in graph.initializer if item.name in used],
    )
    model = helper.make_model(subgraph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    engine = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def evaluate(t, frames, targets):
        empty = np.zeros((1, frames, 100), dtype=np.float32)
        inputs = dict(
            x=empty,
            text_condition=empty,
            speech_condition=empty,
            guidance_scale=np.array(3, dtype=np.float32),
            t=np.array(t, dtype=np.float32),
        )
        return engine.run(targets, inputs)

    times = [np.concatenate(evaluate(t, 18, names[:-1])) for t in cuda.schedule()[:-1]]
    # The export uses a static table up to 1,000 frames and computes longer
    # relative positions dynamically. Retain both branches' rounding.
    positions = [evaluate(0, size, names[-1:])[0][0] for size in (1000, cuda.MAX_FRAMES)]
    return times, positions


def pack(source, output):
    """Write the tensors in the execution order of lux_flow.cu."""
    graph = onnx.load(source).graph
    nodes = {node.name: node for node in graph.node}
    tensors = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    times, positions = embeddings(graph, nodes)

    def weight(key, index=-1):
        return tensors[nodes["/fm_decoder/" + key].input[index]]

    def write(values, *shape):
        array = np.asarray(values, dtype="<f2", order="C")
        if array.shape != shape:
            raise ValueError("Unexpected LuxTTS weight dimensions.")
        output.write(array.tobytes())

    def dense(key, inputs, outputs):
        # In a projection with an activation, the first Add belongs to the activation.
        bias = "/Add_1" if "/fm_decoder/" + key + "/Add_1" in nodes else "/Add"
        write(weight(key + "/MatMul"), inputs, outputs)
        write(weight(key + bias, 0), outputs)

    def block(key, width):
        dense(key + "/in_proj", 512, width)
        dense(key + "/out_proj", width, 512)

    def attention(key, index, kernel):
        block(key + f"self_attn{index}", 48)
        prefix = key + f"conv_module{index}/"
        dense(prefix + "in_proj", 512, 1024)
        conv = prefix + "depthwise_conv/Conv"
        write(weight(conv, 1).reshape(512, -1).T, kernel, 512)
        write(weight(conv, 2), 512)
        dense(prefix + "out_proj", 512, 512)

    write(times, 4, 5, 512)
    dense("in_proj", 300, 512)
    for stage, (count, scale) in enumerate(((2, 1), (2, 2), (4, 4), (4, 2), (4, 1))):
        prefix = f"{stage}/"
        if scale != 1:
            weights = weight(prefix + "downsample/Mul_2").reshape(scale)
            write(np.pad(weights, (0, 8 - scale)), 8)
            write(weight(prefix + "out_combiner/Mul"), 512)
            prefix += "encoder/"
        for layer in range(count):
            key = prefix + f"{layer}/"
            dense(key + "self_attn_weights/in_proj", 512, 272)
            projection = weight(key + "self_attn_weights/linear_pos/MatMul")
            for pos in positions:
                projected = (pos @ projection).reshape(-1, 4, 4).transpose(1, 0, 2)
                write(projected, 4, len(pos), 4)
            block(key + "feed_forward1", 1152)
            dense(key + "nonlin_attention/in_proj", 512, 1152)
            dense(key + "nonlin_attention/out_proj", 384, 512)
            attention(key, 1, 32 // scale - 1)
            block(key + "feed_forward2", 1536)
            write(weight(key + "bypass_mid/Mul"), 512)
            attention(key, 2, 32 // scale - 1)
            block(key + "feed_forward3", 1920)
            write(weight(key + "norm/Sub"), 512)
            write(np.repeat(np.exp(weight(key + "norm/Exp")), 8), 8)
            write(weight(key + "bypass/Mul"), 512)
    dense("out_proj", 512, 100)
    if output.tell() != cuda.WEIGHT_BYTES:
        raise ValueError("Unexpected LuxTTS weight layout.")


def build():
    source = MODELS / "fm_decoder.onnx"
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("Install the CUDA 12 toolkit with nvcc to build this optional decoder.")
    if not source.is_file() or hash_file(source) != ASSETS[source.name][2]:
        raise ValueError("Run call.tools.lux_models first to install the verified public speech decoder.")
    with tempfile.TemporaryDirectory(dir=MODELS) as temp:
        folder = Path(temp)
        library, weights = folder / cuda.LIBRARY, folder / cuda.WEIGHTS
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O3",
                "--use_fast_math",
                "--shared",
                "--gpu-architecture=sm_75",
                "--cudart=shared",
                "-Xcompiler",
                "-fPIC",
                str(Path(__file__).with_name("lux_flow.cu")),
                "-lcublas",
                "-o",
                str(library),
            ],
            check=True,
        )
        print("Compiled the SM 7.5 decoder.", flush=True)
        with weights.open("xb") as out:
            pack(source, out)
        weights.chmod(0o600)
        library.chmod(0o700)
        weights.replace(MODELS / weights.name)
        library.replace(MODELS / library.name)
    print("Prepared the local CUDA speech decoder.")


if __name__ == "__main__":
    build()
