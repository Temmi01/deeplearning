"""Експорт, статична квантизація та CPU-бенчмарк моделі ЛР3."""

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms

HERE = Path(__file__).resolve().parent
CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
QUALITY_BATCH = 64
LATENCY_ROUNDS = 3
WARMUPS = 20
REPEATS = 100


def summarize_rows(rows):
    return {"count": len(rows), "filename_sum": sum(int(Path(r["file"]).stem) for r in rows)}


def read_data_split(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    parts = {part: [row for row in rows if row["part"] == part] for part in ("train", "test")}
    controls = {part: summarize_rows(selected) for part, selected in parts.items()}
    expected = {"train": (1200, 11993084), "test": (1502, 33351444)}
    for part, (count, total) in expected.items():
        if controls[part] != {"count": count, "filename_sum": total}:
            raise ValueError(f"Контроль split.csv для {part} не пройдено: {controls[part]}")
    used = parts["train"] + parts["test"]
    if len({row["file"] for row in used}) != len(used) or any(r["label"] not in CLASSES for r in used):
        raise ValueError("split.csv містить повторені файли або невідомі класи")

    train = sorted(parts["train"], key=lambda row: row["file"])
    indices = np.random.default_rng(0).permutation(len(train))[:200]
    calibration = [train[i] for i in indices]
    calibration_info = summarize_rows(calibration)
    calibration_info["by_class"] = dict(Counter(row["label"] for row in calibration))
    if calibration_info != {
        "count": 200,
        "filename_sum": 1921470,
        "by_class": dict(zip(CLASSES, (40, 35, 36, 33, 29, 27))),
    }:
        raise ValueError(f"Контроль калібрувальної вибірки не пройдено: {calibration_info}")
    calibration_info["files"] = [row["file"] for row in calibration]
    return parts["test"], calibration, controls, calibration_info


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES or checkpoint["img_size"] != 160:
        raise ValueError("Класи або розмір входу в checkpoint не відповідають ЛР3")
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    info = {key: checkpoint[key] for key in ("regime", "seed", "classes", "img_size")}
    with path.open("rb") as stream:
        info["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return model.eval(), info


def export_fp32(model, path, img_size):
    example = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    start = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            model, (example,), str(path), dynamo=False, opset_version=17,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )
    seconds = time.perf_counter() - start
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    counts = Counter(node.op_type for node in graph.graph.node)
    if counts["Conv"] != 20 or counts["BatchNormalization"] != 0:
        raise ValueError("Граф експорту має містити 20 Conv і 0 BatchNormalization")
    return graph, {"seconds": seconds, "conv": counts["Conv"], "batch_normalization": counts["BatchNormalization"]}


def weight_ranges(graph):
    weights = {tensor.name: tensor for tensor in graph.graph.initializer}
    convolutions = []
    for node in graph.graph.node:
        if node.op_type != "Conv":
            continue
        tensor = numpy_helper.to_array(weights[node.input[1]])
        channel_maxima = np.max(np.abs(tensor), axis=(1, 2, 3))
        maximum = float(np.max(channel_maxima))
        median = float(np.median(channel_maxima))
        convolutions.append({"node": node.name, "max_alpha": maximum, "median_alpha": median, "r": maximum / median})
    convolutions.sort(key=lambda row: row["r"], reverse=True)
    median_r = float(np.median([row["r"] for row in convolutions]))
    return {
        "top3": convolutions[:3], "all_convolutions": convolutions,
        "median_r": median_r, "median_bit_loss": math.log2(median_r),
    }


class Images:
    def __init__(self, root, img_size):
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
        self.folders = {}
        for part, source in (("train", "seg_train"), ("test", "seg_test")):
            folder = root / source
            self.folders[part] = folder / source if (folder / source).is_dir() else folder

    def read(self, row):
        path = self.folders[row["part"]] / row["label"] / row["file"]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")).numpy()

    def batches(self, rows):
        for start in range(0, len(rows), QUALITY_BATCH):
            yield np.stack([self.read(row) for row in rows[start:start + QUALITY_BATCH]])


class CalibrationReader(CalibrationDataReader):
    def __init__(self, images, rows):
        self.images = images
        self.rows = rows
        self.rewind()

    def rewind(self):
        self.iterator = iter(self.rows)

    def get_next(self):
        row = next(self.iterator, None)
        return None if row is None else {"input": self.images.read(row)[None, ...]}


def quantize(prepared, output, images, calibration, *, per_channel):
    start = time.perf_counter()
    quantize_static(
        str(prepared), str(output), CalibrationReader(images, calibration),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8, per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - start


def make_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def macro_f1(labels, predictions):
    return float(f1_score(labels, predictions, labels=range(len(CLASSES)), average="macro", zero_division=0))


@torch.no_grad()
def verify_export(model, fp32_session, images, rows, labels):
    torch_classes, fp32_classes = [], []
    max_error = 0.0
    for batch in images.batches(rows):
        torch_logits = model(torch.from_numpy(batch)).numpy()
        fp32_logits, = fp32_session.run(["logits"], {"input": batch})
        max_error = max(max_error, float(np.max(np.abs(torch_logits - fp32_logits))))
        if not np.isfinite(torch_logits).all() or not np.isfinite(fp32_logits).all():
            raise ValueError("Експорт або модель PyTorch повернули нескінченні логіти чи NaN")
        torch_classes.extend(torch_logits.argmax(axis=1))
        fp32_classes.extend(fp32_logits.argmax(axis=1))
    predictions = np.asarray(fp32_classes)
    agreement = float(np.mean(np.asarray(torch_classes) == predictions))
    if max_error >= 1e-3 or agreement != 1.0:
        raise ValueError(f"Експорт не пройшов перевірку: max error={max_error}, agreement={agreement}")
    return predictions, {
        "max_abs_logit_difference": max_error, "argmax_agreement": agreement,
        "pytorch_macro_f1": macro_f1(labels, torch_classes), "fp32_macro_f1": macro_f1(labels, predictions),
    }


def int8_predictions(sessions, images, rows):
    predictions = {name: [] for name in sessions}
    for batch in images.batches(rows):
        for name, session in sessions.items():
            logits, = session.run(["logits"], {"input": batch})
            if not np.isfinite(logits).all():
                raise ValueError(f"{name} повернула нескінченні логіти чи NaN")
            predictions[name].extend(logits.argmax(axis=1))
    return {name: np.asarray(values) for name, values in predictions.items()}


def quality_row(labels, predictions, reference):
    correct = predictions == labels
    fp32_correct = reference == labels
    b = int(np.count_nonzero(correct & ~fp32_correct))
    c = int(np.count_nonzero(fp32_correct & ~correct))
    n = len(labels)
    noise_threshold = 2 * math.sqrt(b + c)
    verdict = "indistinguishable_from_noise"
    if abs(b - c) > noise_threshold:
        verdict = "higher_accuracy" if b > c else "lower_accuracy"
    return {
        "macro_f1": macro_f1(labels, predictions), "accuracy": float(np.mean(correct)),
        "agreement_with_fp32": float(np.mean(predictions == reference)),
        "b": b, "c": c, "accuracy_delta": (b - c) / n,
        "paired_se": math.sqrt(b + c) / n, "noise_threshold_counts": noise_threshold,
        "noise_verdict": verdict,
    }


def measure_latency(sessions, batch):
    feeds = {"input": batch}
    outputs = ["logits"]
    samples = {name: [] for name in sessions}
    for _ in range(LATENCY_ROUNDS):
        for name, session in sessions.items():
            run = session.run
            for _ in range(WARMUPS):
                run(outputs, feeds)
            round_ms = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                run(outputs, feeds)
                elapsed = time.perf_counter() - start
                round_ms.append(elapsed * 1000)
            samples[name].append(round_ms)
    return samples


def latency_summary(samples, path):
    p50, p95 = np.percentile(np.asarray(samples).ravel(), [50, 95]).tolist()
    rounds = [
        {"p50_ms": p50_ms, "p95_ms": p95_ms}
        for p50_ms, p95_ms in np.percentile(samples, [50, 95], axis=1).T.tolist()
    ]
    size = path.stat().st_size
    return {
        "file_bytes": size, "file_mb": size / 1e6, "p50_ms": p50, "p95_ms": p95,
        "rounds": rounds, "round_p50_interval_ms": [min(r["p50_ms"] for r in rounds), max(r["p50_ms"] for r in rounds)],
        "samples_ms_by_round": samples,
    }


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if platform.system() == "Darwin":
        import subprocess

        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def environment():
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {
        "cpu": cpu_name(), "os": platform.platform(), "architecture": platform.machine(),
        "python": platform.python_version(), "pytorch": torch.__version__,
        "torchvision": torchvision.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider", "intra_op_num_threads": 1, "inter_op_num_threads": 1,
        "quality_batch_size": QUALITY_BATCH, "latency_batch_size": 1,
        "graph_optimization": "default", "power_plugged": None if battery is None else battery.power_plugged,
        "system_cpu_percent_before_benchmark": psutil.cpu_percent(interval=1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Шлях до lab3_model.pt")
    parser.add_argument("--split", type=Path, required=True, help="Шлях до split.csv")
    parser.add_argument("--data", type=Path, required=True, help="Тека з seg_train і seg_test")
    parser.add_argument("--out", type=Path, default=HERE, help="Тека для результатів і моделей ONNX")
    parser.add_argument("--weights-only", action="store_true", help="Зупинитися після експорту та аналізу ваг")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    test, calibration, split_info, calibration_info = read_data_split(args.split)
    labels = np.array([CLASSES.index(row["label"]) for row in test])
    torch.set_num_threads(1)
    model, model_info = load_model(args.model)
    images = Images(args.data, model_info["img_size"])
    fp32 = args.out / "lab4_fp32.onnx"
    int8 = args.out / "lab4_int8.onnx"
    per_tensor = args.out / "lab4_int8_per_tensor.onnx"

    print("Експорт FP32 та аналіз ваг", flush=True)
    graph, export_info = export_fp32(model, fp32, model_info["img_size"])
    ranges = weight_ranges(graph)
    if args.weights_only:
        print(json.dumps({key: ranges[key] for key in ("top3", "median_r", "median_bit_loss")}, indent=2))
        return
    del graph

    print("Перевірка відповідності PyTorch та ONNX FP32", flush=True)
    fp32_session = make_session(fp32)
    reference, parity = verify_export(model, fp32_session, images, test, labels)
    export_info.update(parity)
    del model

    print("Підготовка графа та калібрування обох варіантів INT8", flush=True)
    with TemporaryDirectory(prefix="quant-prep-", dir=args.out) as workdir:
        prepared = Path(workdir) / "lab4_prep.onnx"
        start = time.perf_counter()
        quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
        quantization = {"preprocess_seconds": time.perf_counter() - start}
        quantization["per_channel_seconds"] = quantize(prepared, int8, images, calibration, per_channel=True)
        quantization["per_tensor_seconds"] = quantize(prepared, per_tensor, images, calibration, per_channel=False)

    print("Оцінювання якості FP32 і INT8", flush=True)
    int8_session = make_session(int8)
    tensor_session = make_session(per_tensor)
    predictions = int8_predictions({"int8": int8_session, "int8_per_tensor": tensor_session}, images, test)
    del tensor_session
    quality = {name: quality_row(labels, values, reference) for name, values in {"fp32": reference, **predictions}.items()}
    quality["test_count"] = len(test)
    p = quality["fp32"]["accuracy"]
    quality["fp32_accuracy_se"] = math.sqrt(p * (1 - p) / len(test))

    print("Три раунди вимірювання затримки FP32 і INT8", flush=True)
    first_image = {"file": test[0]["file"], "label": test[0]["label"]}
    batch = images.read(test[0])[None, ...]
    env = environment()
    samples = measure_latency({"fp32": fp32_session, "int8": int8_session}, batch)
    latency = {name: latency_summary(samples[name], path) for name, path in (("fp32", fp32), ("int8", int8))}
    f, q = latency["fp32"], latency["int8"]
    f_min, f_max = f["round_p50_interval_ms"]
    q_min, q_max = q["round_p50_interval_ms"]
    latency.update({
        "first_test_image": first_image, "input_shape": list(batch.shape), "input_dtype": str(batch.dtype),
        "round_count": LATENCY_ROUNDS, "warmups_per_round": WARMUPS, "samples_per_round": REPEATS,
        "file_compression": f["file_bytes"] / q["file_bytes"],
        "p50_speedup": f["p50_ms"] / q["p50_ms"], "p95_speedup": f["p95_ms"] / q["p95_ms"],
        "difference_measured": f_max < q_min or q_max < f_min,
    })

    results = {
        "model": model_info, "split": split_info, "calibration": calibration_info, "export": export_info,
        "quantization": quantization, "quality": quality, "weight_ranges": ranges,
        "latency": latency, "environment": env,
    }
    output = args.out / "lab4_results.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Результати збережено у {output}", flush=True)


if __name__ == "__main__":
    main()
