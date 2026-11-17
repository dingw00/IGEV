import argparse
import gc
import glob
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from core.igev_stereo import IGEVStereo
from core.utils.utils import InputPadder


class StereoExportWrapper(torch.nn.Module):
    """固定迭代次数并统一模型调用形式，供 ONNX 导出器跟踪计算图。"""

    def __init__(self, model, iterations):
        super().__init__()
        self.model = model
        self.iterations = iterations

    def forward(self, image1, image2):
        """接收左右图像，返回模型最终视差预测。"""
        return self.model(image1, image2, iters=self.iterations, test_mode=True)


def parse_args():
    """解析导出、精度、输入尺寸和 TensorRT 构建配置，并校验参数组合。"""
    parser = argparse.ArgumentParser(
        description="Export IGEV-Stereo to ONNX, build with trtexec, and compare predictions."
    )
    # 指定 checkpoint 与左右目样本；这些图片用于导出后的 PyTorch/ONNX 精度对比。
    parser.add_argument("--restore_ckpt", default=str(SCRIPT_DIR / "pretrained_models/sceneflow.pth"))
    parser.add_argument("--left_imgs", default=str(SCRIPT_DIR / "demo-imgs/*/im0.png"))
    parser.add_argument("--right_imgs", default=str(SCRIPT_DIR / "demo-imgs/*/im1.png"))
    parser.add_argument("--from_onnx", help="ONNX input for TensorRT; generated if missing")
    parser.add_argument("--engine_output", default=str(SCRIPT_DIR / "converted_models/igev_stereo_fp32.engine"))
    # 控制 TensorRT 构建目标、数值精度与可选 FP16 模块范围。
    parser.add_argument(
        "--builderOptimizationLevel",
        type=int, choices=range(6), default=None,
        help="TensorRT builder optimization level (0-5); uses TensorRT's default when omitted",
    )
    parser.add_argument("--target", choices=("onnx", "trt", "all"), default="all")
    parser.add_argument("--precision", choices=("fp32", "fp16", "mixed"), default="fp32")
    parser.add_argument(
        "--onnx_compact_constants", action="store_true",
        help="Save an *_optimized.onnx copy with large FP32 zero Constants compacted and identical Constants deduplicated",
    )
    parser.add_argument(
        "--fp16_modules", nargs="+", default=None,
        help="For mixed precision, module scopes whose convolutions and simple activations use FP16",
    )
    # 导出固定输入尺寸；batch、迭代数和 opset 会共同决定 ONNX 图的接口与展开结构。
    parser.add_argument("--input_width", type=int, default=1280, help="Fixed input width in pixels (multiple of 32)")
    parser.add_argument("--input_height", type=int, default=1024, help="Fixed input height in pixels (multiple of 32)")
    parser.add_argument("--batch_size", type=int, default=1, help="Fixed input batch size; validation repeats each pair")
    parser.add_argument("--max_samples", type=int, default=0, help="0 uses every image pair")
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--device", default="cuda:0")
    # 以下参数直接配置 IGEVStereo 的特征维度、相关金字塔和 GRU 更新层级。
    # hidden_dims 为各级 GRU 隐状态通道数，同时用于上下文编码器输出维度。
    parser.add_argument("--hidden_dims", nargs="+", type=int, default=[128, 128, 128])
    # corr_levels 决定相关金字塔层数；corr_radius 决定每层查询中心左右的采样半径。
    parser.add_argument("--corr_levels", type=int, default=2)
    parser.add_argument("--corr_radius", type=int, default=4)
    # n_downsample 控制特征下采样倍率；n_gru_layers 控制迭代更新所用的 GRU 层数。
    parser.add_argument("--n_downsample", type=int, default=2)
    parser.add_argument("--n_gru_layers", type=int, default=3)
    # max_disp 限定网络构造/搜索的最大视差范围。
    parser.add_argument("--max_disp", type=int, default=192)
    args = parser.parse_args()
    if args.precision == "mixed" and not args.fp16_modules:
        parser.error("--precision mixed requires --fp16_modules.")
    if args.fp16_modules and args.precision != "mixed":
        parser.error("--fp16_modules requires --precision mixed.")
    if args.from_onnx is None:
        args.from_onnx = str(
            SCRIPT_DIR / "converted_models" / f"igev_stereo_{args.precision}.onnx"
        )
    if args.batch_size < 1:
        parser.error("--batch_size must be positive.")
    if any(size <= 0 or size % 32 for size in (args.input_width, args.input_height)):
        parser.error("--input_width and --input_height must be positive multiples of 32.")
    return args


def find_image_pairs(left_pattern, right_pattern, max_samples):
    """按文件名排序左右图像并配对，检查数量一致后限制样本数。"""
    left_images = sorted(glob.glob(left_pattern, recursive=True))
    right_images = sorted(glob.glob(right_pattern, recursive=True))
    if not left_images or not right_images:
        raise FileNotFoundError(
            f"No demo images found: left={left_pattern!r}, right={right_pattern!r}"
        )
    if len(left_images) != len(right_images):
        raise ValueError(
            f"Left/right image counts differ: {len(left_images)} vs {len(right_images)}"
        )
    pairs = list(zip(left_images, right_images))
    if max_samples > 0:
        pairs = pairs[:max_samples]
    return pairs


def load_pair(left_path, right_path, device, input_width, input_height, batch_size):
    """将一对 RGB 图像缩放、转换为 NCHW 张量并填充到网络步长。"""
    with Image.open(left_path) as image:
        image1 = image.convert("RGB")
    with Image.open(right_path) as image:
        image2 = image.convert("RGB")
    if image1.size != image2.size:
        raise ValueError(
            f"Stereo pair dimensions differ: {left_path}={image1.size}, "
            f"{right_path}={image2.size}"
        )

    images = [
        np.asarray(image.resize((input_width, input_height), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
        for image in (image1, image2)
    ]
    tensors = [
        torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).repeat(batch_size, 1, 1, 1).float().to(device)
        for image in images
    ]
    padder = InputPadder(tensors[0].shape, divis_by=32)
    padded = padder.pad(*tensors)
    return padded[0].contiguous(), padded[1].contiguous(), padder


def load_model(args, device):
    """以严格权重匹配加载 FP32 模型，并关闭可能影响复现的 TF32 设置。"""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # 构造网络结构配置：hidden_dims 定义各 GRU 隐状态宽度，其余字段控制编码器、相关体和更新层。
    # 导出前固定为 FP32；FP16 或混合精度在 ONNX 导出后单独转换，避免权重加载时改动模型参数。
    model_args = SimpleNamespace(
        # 逐级隐状态维数；同一列表也作为上下文编码器的输出通道配置。
        hidden_dims=args.hidden_dims,
        # 相关体金字塔的尺度数，以及每次迭代局部查询的横向邻域半径。
        corr_levels=args.corr_levels,
        corr_radius=args.corr_radius,
        # 特征编码降采样级数和并行 GRU 更新层数。
        n_downsample=args.n_downsample,
        n_gru_layers=args.n_gru_layers,
        # 构造视差相关体时允许的最大视差。
        max_disp=args.max_disp,
        # 权重加载与追踪始终使用 FP32，精度转换在 ONNX 图阶段执行。
        mixed_precision=False,
        precision_dtype="float32",
    )
    model = IGEVStereo(model_args)
    checkpoint = torch.load(args.restore_ckpt, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a state_dict or a 'model' state_dict.")
    if checkpoint and all(name.startswith("module.") for name in checkpoint):
        checkpoint = {name.removeprefix("module."): value for name, value in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    model.to(device).eval()
    model.freeze_bn()
    return model


def create_export_inputs(args, device):
    """生成固定尺寸 FP32 示例张量，供导出器推断图输入形状。"""
    shape = (args.batch_size, 3, args.input_height, args.input_width)
    image1 = torch.randn(shape, dtype=torch.float32, device=device)
    image2 = torch.randn(shape, dtype=torch.float32, device=device)
    padder = InputPadder(shape, divis_by=32)
    image1, image2 = padder.pad(image1, image2)
    return image1.contiguous(), image2.contiguous()


def export_onnx(model, example1, example2, output_path, opset, iterations):
    """导出固定输入尺寸的 ONNX 图，并固定输入、输出张量名称。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = StereoExportWrapper(model, iterations=iterations).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (example1, example2),
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["leftImage", "rightImage"],
            output_names=["disparity"],
            dynamic_axes=None,
            dynamo=False,
        )
    return output_path


def make_fp16_onnx(fp32_path, fp16_path, fp16_modules=None):
    """转换 ONNX 精度；可选择全图转换或只转换指定模块，并保持模型 I/O 为 FP32。"""
    try:
        import onnx
        from onnxruntime.transformers.float16 import (
            DEFAULT_OP_BLOCK_LIST,
            convert_float_to_float16,
        )
        from onnxruntime.transformers.onnx_model import OnnxModel
    except ImportError as exc:
        raise RuntimeError(
            "FP16 ONNX conversion needs onnx and onnxruntime-gpu installed."
        ) from exc

    model = onnx.load(str(fp32_path))
    node_block_list = None
    if fp16_modules:
        # 除白名单模块外都阻止转换，从而让混合精度范围由模块 scope 控制。
        allowed_ops = {"Conv", "ConvTranspose", "Relu", "LeakyRelu", "Clip"}
        selected_names = set()
        for module_name in fp16_modules:
            scope = re.compile(r"^/model/" + re.escape(module_name).replace(r"\.", "/") + r"(?:_\d+)?/")
            matches = {
                node.name for node in model.graph.node
                if scope.match(node.name) and node.op_type in allowed_ops
            }
            if not matches:
                raise ValueError(f"No convertible ONNX nodes found for module {module_name!r}.")
            selected_names.update(matches)
        node_block_list = [
            node.name for node in model.graph.node if node.name not in selected_names
        ]
        print(f"FP16 modules: {', '.join(fp16_modules)}; selected {len(selected_names)} nodes")
    converted = convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=[*DEFAULT_OP_BLOCK_LIST, "GridSample"],
        node_block_list=node_block_list,
    )
    if fp16_modules:
        # GridSample 等 FP32 节点两侧不能因转换器插入的往返 Cast 而额外量化。
        value_types = {
            value.name: value.type.tensor_type.elem_type
            for value in [*converted.graph.input, *converted.graph.output, *converted.graph.value_info]
        }
        producers = {output: node for node in converted.graph.node for output in node.output}
        for node in converted.graph.node:
            if node.op_type != "Cast" or not any(
                attribute.name == "to" and attribute.i == onnx.TensorProto.FLOAT
                for attribute in node.attribute
            ):
                continue
            producer = producers.get(node.input[0])
            if producer is not None and producer.op_type == "Cast" and any(
                attribute.name == "to" and attribute.i == onnx.TensorProto.FLOAT16
                for attribute in producer.attribute
            ) and value_types.get(producer.input[0]) == onnx.TensorProto.FLOAT:
                node.op_type = "Identity"
                node.input[0] = producer.input[0]
                del node.attribute[:]
    # 共享值可能被转换器重复发出 Cast/Identity；只保留签名相同的一份节点。
    graph_model = OnnxModel(converted)
    cast_outputs = {}
    duplicate_casts = []
    for node in converted.graph.node:
        if node.op_type not in ("Cast", "Identity"):
            continue
        output_name = node.output[0]
        signature = (
            node.op_type,
            tuple(node.input),
            tuple(attribute.SerializeToString() for attribute in node.attribute),
            node.domain,
        )
        if output_name in cast_outputs:
            if cast_outputs[output_name] != signature:
                raise ValueError(f"Conflicting Cast nodes produce {output_name!r}.")
            duplicate_casts.append(node)
        else:
            cast_outputs[output_name] = signature
    graph_model.remove_nodes(duplicate_casts)
    graph_model.topological_sort()
    if fp16_modules:
        # 先改写消费者输入，再移除临时 Identity 并裁剪不再使用的图节点。
        graph_outputs = {output.name for output in converted.graph.output}
        aliases = {}
        identities = []
        for node in converted.graph.node:
            for index, input_name in enumerate(node.input):
                node.input[index] = aliases.get(input_name, input_name)
            if node.op_type == "Identity" and node.output[0] not in graph_outputs:
                aliases[node.output[0]] = node.input[0]
                identities.append(node)
        graph_model.remove_nodes(identities)
        graph_model.prune_graph(allow_remove_graph_inputs=False)
        graph_model.topological_sort()
    onnx.checker.check_model(converted)
    fp16_path = Path(fp16_path)
    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, str(fp16_path))
    return fp16_path


def optimized_onnx_path(model_path):
    """保留已有优化后缀，否则生成相邻副本路径。"""
    source = Path(model_path)
    return source if source.stem.endswith("_optimized") else source.with_name(
        source.stem + "_optimized" + source.suffix
    )


def print_model_sizes(*model_paths):
    """报告本次生成模型的实际文件大小。"""
    print("\nModel file sizes:")
    for model_path in model_paths:
        path = Path(model_path)
        size = path.stat().st_size
        print(f"  {path}: {size / (1 << 20):.3f} MiB ({size:,} bytes)")


def optimize_onnx_constants(model_path, output_path):
    """压缩导出图中的大型零常量并去重，不修改权重、精度或模型接口。"""
    import hashlib
    import onnx
    from onnx import helper, numpy_helper

    source = Path(model_path)
    destination = Path(output_path)
    model = onnx.load(str(source))
    original_nodes = len(model.graph.node)
    original_bytes = source.stat().st_size
    # 旧导出器会把 GridSample 的 zeros_like 坐标展开成重复的大型 Constant。
    # 默认尺寸/32 次迭代的历史模型中，128 份零张量占约 360 MiB，远大于权重。
    # ConstantOfShape 只需保存 INT64 形状和单个 FP32 零；这减少 ONNX 存储，
    # 不保证 TRT engine 或显存变小，因为构建器可能再次把零张量常量折叠展开。
    used_names = {
        name for node in model.graph.node for name in (*node.input, *node.output)
    } | {value.name for value in model.graph.initializer}
    replacements = []
    signatures = {}
    aliases = {}
    graph_outputs = {value.name for value in model.graph.output}
    # 子图可能通过作用域捕获顶层常量；此类图保留原输出名，不做顶层别名去重。
    has_subgraphs = any(
        attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for node in model.graph.node for attribute in node.attribute
    )
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = aliases.get(name, name)
        if node.op_type != "Constant" or node.domain not in ("", "ai.onnx") or len(node.output) != 1:
            replacements.append(node)
            continue

        # 忽略节点名、输出名及 tensor 的描述性名称，只对完全相同的属性去重。
        # 使用序列化属性而非数值近似比较，避免把不同 dtype、形状或正负零合并。
        normalized_attributes = []
        for attribute in node.attribute:
            normalized = onnx.AttributeProto()
            normalized.CopyFrom(attribute)
            if normalized.type == onnx.AttributeProto.TENSOR:
                normalized.t.ClearField("name")
            normalized_attributes.append(normalized)
        signature = hashlib.sha256(b"".join(
            attribute.SerializeToString()
            for attribute in sorted(normalized_attributes, key=lambda value: value.name)
        )).digest()
        output = node.output[0]
        if signature in signatures and not has_subgraphs:
            canonical = signatures[signature]
            if output in graph_outputs:
                replacements.append(helper.make_node("Identity", [canonical], [output]))
            else:
                aliases[output] = canonical
            continue
        signatures[signature] = output

        tensor = next((
            attribute.t for attribute in node.attribute
            if attribute.name == "value" and attribute.type == onnx.AttributeProto.TENSOR
        ), None)
        if tensor is not None and tensor.data_type == onnx.TensorProto.FLOAT:
            values = numpy_helper.to_array(tensor)
            # 仅压缩至少 1 MiB 的 FP32 全正零，避免小常量增加节点开销。
            # 位级检查保留 -0.0；直接用 values == 0 会错误地把负零也替换成正零。
            if values.nbytes >= 1 << 20 and np.all(values.view(np.uint32) == 0):
                shape_name = output + "_compact_shape"
                while shape_name in used_names:
                    shape_name += "_"
                used_names.add(shape_name)
                model.graph.initializer.append(numpy_helper.from_array(
                    np.asarray(values.shape, dtype=np.int64), name=shape_name,
                ))
                replacements.append(helper.make_node(
                    "ConstantOfShape", [shape_name], [output], name=node.name,
                    value=numpy_helper.from_array(np.array([0], dtype=np.float32)),
                ))
                continue
        replacements.append(node)

    # 按原拓扑顺序重建节点，保留图输出名；先 checker 再保存，避免留下无效模型。
    del model.graph.node[:]
    model.graph.node.extend(replacements)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(destination))
    print(
        f"ONNX constants: {original_nodes} -> {len(model.graph.node)} nodes; "
        f"{original_bytes / (1 << 20):.3f} -> {destination.stat().st_size / (1 << 20):.3f} MiB; "
        f"saved {destination}"
    )
    return destination


def create_onnx_session(model_path):
    """创建仅使用 CUDA EP 的 ORT 会话，并关闭 TF32 和 CPU 回退。"""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX validation needs ONNX Runtime GPU. Install onnxruntime-gpu."
        ) from exc

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "ONNX Runtime has no CUDAExecutionProvider; install a CUDA-compatible "
            "onnxruntime-gpu build. CPU fallback is disabled by design."
        )
    options = ort.SessionOptions()
    options.log_severity_level = 0
    options.log_verbosity_level = 1
    options.use_deterministic_compute = True
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        str(model_path), sess_options=options,
        providers=[("CUDAExecutionProvider", {"use_tf32": "0"})],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime did not select CUDAExecutionProvider.")
    return session


def onnx_input_names(session):
    """按左右目顺序识别当前 ONNX 导出器使用的输入名称。"""
    names = {info.name for info in session.get_inputs()}
    for pair in (("leftImage", "rightImage"), ("image1", "image2")):
        if names == set(pair):
            return pair
    raise ValueError(f"Unsupported ONNX stereo input names: {sorted(names)}.")


def run_onnx(session, image1, image2):
    """按模型声明的输入名称提交左右图像，并返回视差输出。"""
    left_name, right_name = onnx_input_names(session)
    outputs = session.run(
        ["disparity"],
        {
            left_name: image1.detach().cpu().numpy(),
            right_name: image2.detach().cpu().numpy(),
        },
    )
    return outputs[0]


def build_tensorrt_engine(onnx_path, engine_path, optimization_level=None):
    """调用 trtexec 构建 engine；只保存模型，不在构建命令中执行推理。"""
    if optimization_level is not None and optimization_level not in range(6):
        raise ValueError("TensorRT optimization level must be between 0 and 5.")
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--noTF32",
        "--skipInference",
    ]
    if optimization_level is not None:
        command.append(f"--builderOptimizationLevel={optimization_level}")
    print(f"Running TensorRT conversion: {' '.join(command)}")
    subprocess.run(command, check=True)
    return engine_path


class TensorRTEngine:
    """封装固定尺寸 TensorRT engine 的加载、异步推理和资源释放。"""

    def __init__(self, engine_path, device):
        """加载 engine 并检查其输入、输出名称及执行上下文。"""
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.device = device
        self.execution_stream = torch.cuda.Stream(device=device)
        if self.context is None:
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                memory_status = (
                    f"GPU memory currently free: {free_bytes / (1 << 30):.2f} GiB "
                    f"of {total_bytes / (1 << 30):.2f} GiB."
                )
            except RuntimeError:
                memory_status = "Could not query current GPU memory."
            raise RuntimeError(
                f"TensorRT failed to create an execution context for {engine_path}. "
                "The engine may require about 1.7 GiB of GPU memory for its context; "
                f"free GPU memory or close other GPU workloads and retry. {memory_status}"
            )
        self.legacy = not hasattr(self.engine, "num_io_tensors")
        if self.legacy:
            input_names = [
                self.engine.get_binding_name(index)
                for index in range(self.engine.num_bindings)
                if self.engine.binding_is_input(index)
            ]
            output_names = [
                self.engine.get_binding_name(index)
                for index in range(self.engine.num_bindings)
                if not self.engine.binding_is_input(index)
            ]
        else:
            input_names = []
            output_names = []
            for index in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(index)
                if self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.INPUT:
                    input_names.append(name)
                else:
                    output_names.append(name)

        supported_input_pairs = (("leftImage", "rightImage"), ("image1", "image2"))
        self.input_names = next(
            (pair for pair in supported_input_pairs if set(pair) == set(input_names)),
            None,
        )
        if self.input_names is None:
            raise RuntimeError(
                "Unsupported TensorRT stereo input names: "
                f"{input_names}. Expected leftImage/rightImage or image1/image2."
            )
        if len(output_names) != 1:
            raise RuntimeError(
                f"TensorRT stereo engine must have exactly one output, got {output_names}."
            )

    def close(self):
        """等待私有 CUDA stream 完成后释放 TensorRT 对象。"""
        try:
            self.execution_stream.synchronize()
        finally:
            self.context = None
            self.engine = None
            self.runtime = None
            self.execution_stream = None

    def __call__(self, image1, image2):
        """将左右图像送入 engine，在私有 stream 推理并返回 CPU 视差数组。"""
        inputs = {
            self.input_names[0]: image1.contiguous(),
            self.input_names[1]: image2.contiguous(),
        }
        caller_stream = torch.cuda.current_stream(self.device)
        stream = self.execution_stream
        # 等待调用方先前的输入生产任务完成，再在独立 stream 中提交 TensorRT。
        stream.wait_stream(caller_stream)
        if self.legacy:
            bindings = [0] * self.engine.num_bindings
            for name, tensor in inputs.items():
                index = self.engine.get_binding_index(name)
                if tuple(self.engine.get_binding_shape(index)) != tuple(tensor.shape):
                    raise ValueError(f"TensorRT input shape mismatch for {name}: {tuple(tensor.shape)}")
                bindings[index] = tensor.data_ptr()
            for index in range(self.engine.num_bindings):
                if not self.engine.binding_is_input(index):
                    shape = tuple(self.context.get_binding_shape(index))
                    output = torch.empty(shape, device=self.device, dtype=torch.float32)
                    bindings[index] = output.data_ptr()
            if not self.context.execute_async_v2(bindings, stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed.")
        else:
            for name, tensor in inputs.items():
                if tuple(self.engine.get_tensor_shape(name)) != tuple(tensor.shape):
                    raise ValueError(f"TensorRT input shape mismatch for {name}: {tuple(tensor.shape)}")
                self.context.set_tensor_address(name, tensor.data_ptr())
            outputs = []
            for index in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(index)
                if self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.OUTPUT:
                    shape = tuple(self.context.get_tensor_shape(name))
                    dtype = torch.float16 if self.engine.get_tensor_dtype(name) == self.trt.float16 else torch.float32
                    output = torch.empty(shape, device=self.device, dtype=dtype)
                    self.context.set_tensor_address(name, output.data_ptr())
                    outputs.append(output)
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT inference failed.")
            stream.synchronize()
            return outputs[0].float().cpu().numpy()

        stream.synchronize()
        return output.float().cpu().numpy()


def error_metrics(reference, prediction):
    """计算视差像素误差的最大绝对值、平均绝对值和 RMSE。"""
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)
    absolute = np.abs(difference)
    return float(absolute.max()), float(absolute.mean()), float(np.sqrt(np.mean(difference ** 2)))


def export_precision_onnx(model, example1, example2, onnx_path, args):
    """FP32 直接导出；FP16/mixed 先导出 FP32，再执行 ONNX 精度转换。"""
    onnx_path = Path(onnx_path)
    if args.precision == "fp32":
        return export_onnx(
            model, example1, example2, onnx_path, args.opset, args.valid_iters
        )

    fp32_stem = onnx_path.stem.replace(args.precision, "fp32")
    if fp32_stem == onnx_path.stem:
        fp32_stem = f"{onnx_path.stem}_fp32"
    fp32_path = onnx_path.with_name(fp32_stem + onnx_path.suffix)
    export_onnx(model, example1, example2, fp32_path, args.opset, args.valid_iters)
    return make_fp16_onnx(
        fp32_path, onnx_path,
        fp16_modules=args.fp16_modules if args.precision == "mixed" else None,
    )


def print_table(rows):
    """对齐打印逐图 ONNX 与 PyTorch 的视差误差指标。"""
    headers = ("Backend", "Image pair", "Max abs", "Mean abs", "RMSE")
    table = [headers]
    table.extend(
        (backend, name, f"{maximum:.6f}", f"{mean:.6f}", f"{rmse:.6f}")
        for backend, name, maximum, mean, rmse in rows
    )
    widths = [max(len(str(row[column])) for row in table) for column in range(len(headers))]
    print("\n" + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(table[0])))
    print("-+-".join("-" * width for width in widths))
    for row in table[1:]:
        print(" | ".join(str(value).ljust(widths[i]) for i, value in enumerate(row)))


def main():
    """按目标导出 ONNX、运行 ONNX 精度对比或构建 TensorRT engine。"""
    args = parse_args()
    from_onnx = Path(args.from_onnx)
    if args.target == "trt" and from_onnx.is_file():
        if args.onnx_compact_constants:
            from_onnx = optimize_onnx_constants(from_onnx, optimized_onnx_path(from_onnx))
        trt_engine_path = build_tensorrt_engine(
            from_onnx, args.engine_output,
            optimization_level=args.builderOptimizationLevel,
        )
        print(f"Saved TensorRT engine: {trt_engine_path}")
        print_model_sizes(from_onnx, trt_engine_path)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PyTorch and ONNX-GPU validation.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must identify a CUDA device, for example cuda:0.")

    pairs = find_image_pairs(args.left_imgs, args.right_imgs, args.max_samples)
    prepared = []
    for left_path, right_path in pairs:
        image1, image2, padder = load_pair(
            left_path, right_path, device, args.input_width, args.input_height, args.batch_size
        )
        prepared.append((left_path, image1, image2, padder))
    model = load_model(args, device)

    print(f"Fixed input shape (NCHW), both images: {(args.batch_size, 3, args.input_height, args.input_width)}")
    print(f"Using {len(prepared)} pair(s); ONNX Runtime provider must be CUDAExecutionProvider.")
    rows = []
    if args.target != "trt" or not from_onnx.is_file():
        example1, example2 = create_export_inputs(args, device)
        from_onnx = export_precision_onnx(
            model, example1, example2, from_onnx, args
        )
        del example1, example2
        print(f"Saved {args.precision.upper()} ONNX: {from_onnx}")

    # 先完成精度转换，再可选地压缩常量；验证与 TRT 构建都使用同一个优化后文件。
    if args.onnx_compact_constants:
        from_onnx = optimize_onnx_constants(from_onnx, optimized_onnx_path(from_onnx))

    if args.target != "trt":
        onnx_session = create_onnx_session(from_onnx)
        with torch.inference_mode():
            for left_path, image1, image2, padder in prepared:
                torch_output = model(image1, image2, iters=args.valid_iters, test_mode=True)
                reference = padder.unpad(torch_output.float()).cpu().numpy()
                name = Path(left_path).parent.name

                onnx_output = run_onnx(onnx_session, image1, image2)
                onnx_output = padder.unpad(torch.from_numpy(onnx_output).to(device).float())
                rows.append(("ONNX-GPU", name, *error_metrics(reference, onnx_output.cpu().numpy())))

        del onnx_session, torch_output, reference, onnx_output
        gc.collect()
        torch.cuda.empty_cache()

    if args.target in ("trt", "all"):
        trt_engine_path = build_tensorrt_engine(
            from_onnx, args.engine_output,
            optimization_level=args.builderOptimizationLevel,
        )
        print(f"Saved TensorRT engine: {trt_engine_path}")
        print_model_sizes(from_onnx, trt_engine_path)
        return

    print(f"Reference: PyTorch FP32, iterations={args.valid_iters}")
    print_table(rows)


if __name__ == "__main__":
    main()