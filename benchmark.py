import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def measure(function, repeats, warmup):
    for _ in range(warmup):
        function()

    samples = []

    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        elapsed = time.perf_counter_ns() - start
        samples.append(elapsed / 1_000_000.0)

    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--fpga-runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error("Image does not exist")

    if min(args.repeats, args.fpga_runs, args.threads) < 1:
        parser.error("Repeat counts and threads must be positive")

    if args.warmup < 0:
        parser.error("Warmup must be nonnegative")

    # Set before importing numerical libraries.
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ[variable] = str(args.threads)

    import numpy as np
    import torch
    from PIL import Image, ImageOps

    from fixed_model import FixedCNN
    from model import MNISTCNN
    from demo import JTAGClient

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    with Image.open(args.image) as original:
        image = original.convert("L")

    if args.invert:
        image = ImageOps.invert(image)

    if image.size != (28, 28):
        image = image.resize(
            (28, 28), Image.Resampling.LANCZOS
        )

    pixels = np.array(image, dtype=np.uint8)
    payload = image.tobytes()

    # Prepare both representations outside computation timing.
    input_q8 = (
        (pixels.astype(np.int64) * 256 + 127) // 255
    )[None, None, :, :]

    float_input = (
        torch.from_numpy(pixels.copy())
        .float()[None, None, :, :]
        / 255.0
    )

    fixed = FixedCNN()
    p = fixed.parameters

    checkpoint = torch.load(
        ROOT / "outputs" / "cnn_best.pth",
        map_location="cpu",
        weights_only=True,
    )

    float_model = MNISTCNN()
    float_model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    float_model.eval()

    def fixed_predict():
        # Input scaling is already done, as it is before the
        # FPGA's inference cycle counter starts.
        conv1, _ = fixed.convolution(
            input_q8, p["conv1_weight"], p["conv1_bias"]
        )
        pool1 = fixed.pool_relu(conv1)

        conv2, _ = fixed.convolution(
            pool1, p["conv2_weight"], p["conv2_bias"]
        )
        pool2 = fixed.pool_relu(conv2)

        scores = (
            pool2.reshape(1, 48) @ p["fc_weight"].T
            + p["fc_bias"][None, :]
        )
        return int(scores.argmax(axis=1)[0])

    def float_predict():
        scores = float_model(float_input)
        return int(scores.argmax(dim=1).item())

    print("Benchmarking CPU implementations...", flush=True)

    with torch.inference_mode():
        fixed_prediction = fixed_predict()
        float_prediction = float_predict()

        fixed_samples = measure(
            fixed_predict, args.repeats, args.warmup
        )
        float_samples = measure(
            float_predict, args.repeats, args.warmup
        )

    # Connect to the already-programmed FPGA.
    quartus = Path(r"C:\intelFPGA_lite\16.1\quartus")
    dll_folder = quartus / "bin64"

    os.environ["QUARTUS_ROOTDIR"] = str(quartus)
    os.environ["PATH"] = (
        str(dll_folder) + os.pathsep + os.environ["PATH"]
    )
    dll_handle = os.add_dll_directory(str(dll_folder))

    import intel_jtag_uart

    link = intel_jtag_uart.intel_jtag_uart()

    fpga_compute_samples = []
    fpga_transaction_samples = []
    cycle_samples = []

    try:
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            link.read()
            time.sleep(0.01)

        client = JTAGClient(link)
        client.write_all(b"P")
        client.expect(b"K")

        for run in range(args.fpga_runs):
            start = time.perf_counter_ns()

            client.write_all(b"I")
            client.expect(b"R")

            for offset in range(0, 784, 32):
                client.write_all(payload[offset:offset + 32])
                client.expect(b"A")

            packet = client.read_exact(8)

            transaction_ms = (
                time.perf_counter_ns() - start
            ) / 1_000_000.0

            if packet[0] != ord("D"):
                raise RuntimeError("Invalid FPGA result packet")

            fpga_prediction = packet[1]
            cycles = int.from_bytes(packet[2:6], "little")
            checksum = int.from_bytes(packet[6:8], "little")

            if checksum != (sum(payload) & 0xFFFF):
                raise RuntimeError("Input checksum mismatch")

            if fpga_prediction != fixed_prediction:
                raise RuntimeError(
                    f"Prediction mismatch: "
                    f"fixed CPU={fixed_prediction}, "
                    f"FPGA={fpga_prediction}"
                )

            if cycles <= 0:
                raise RuntimeError("Invalid FPGA cycle count")

            compute_ms = cycles / 50_000.0

            cycle_samples.append(cycles)
            fpga_compute_samples.append(compute_ms)
            fpga_transaction_samples.append(transaction_ms)

            print(
                f"FPGA run {run + 1}: "
                f"prediction={fpga_prediction}, "
                f"compute={compute_ms:.4f} ms, "
                f"transaction={transaction_ms:.2f} ms",
                flush=True,
            )

    finally:
        link.close()

    methods = {
        "NumPy fixed-point CPU": fixed_samples,
        "PyTorch FP32 CPU": float_samples,
        "FPGA compute": fpga_compute_samples,
        "FPGA upload+compute+response": fpga_transaction_samples,
    }

    print("\nRESULTS: batch size 1")
    print(f"Image: {args.image}")
    print(f"CPU thread setting: {args.threads}")
    print(f"Fixed CPU / FPGA prediction: {fixed_prediction}")
    print(f"FP32 CPU prediction: {float_prediction}")
    print()
    print(f"{'Implementation':32s} {'Minimum ms':>12s} {'Median ms':>12s}")

    for name, samples in methods.items():
        print(
            f"{name:32s} "
            f"{min(samples):12.4f} "
            f"{statistics.median(samples):12.4f}"
        )

    fpga_compute = statistics.median(fpga_compute_samples)
    fpga_total = statistics.median(fpga_transaction_samples)

    comparisons = {}

    for name, samples in (
        ("NumPy fixed-point CPU", fixed_samples),
        ("PyTorch FP32 CPU", float_samples),
    ):
        cpu_ms = statistics.median(samples)
        compute_ratio = cpu_ms / fpga_compute
        transaction_ratio = cpu_ms / fpga_total

        comparisons[name] = {
            "cpu_median_ms": cpu_ms,
            "cpu_time_divided_by_fpga_compute": compute_ratio,
            "cpu_time_divided_by_fpga_transaction": transaction_ratio,
        }

        print(f"\nCompared with {name}:")

        if compute_ratio >= 1.0:
            print(
                f"FPGA computation is {compute_ratio:.3f}x faster."
            )
        else:
            print(
                f"CPU computation is "
                f"{1.0 / compute_ratio:.3f}x faster."
            )

        if transaction_ratio >= 1.0:
            print(
                f"Complete FPGA transaction is "
                f"{transaction_ratio:.3f}x faster."
            )
        else:
            print(
                f"CPU inference is "
                f"{1.0 / transaction_ratio:.3f}x faster "
                f"than the complete FPGA transaction."
            )

    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)

    summary = {
        "image": str(args.image.resolve()),
        "batch_size": 1,
        "cpu_threads": args.threads,
        "cpu_repeats": args.repeats,
        "cpu_warmup": args.warmup,
        "fpga_runs": args.fpga_runs,
        "fpga_clock_hz": 50_000_000,
        "fpga_cycles": cycle_samples,
        "fixed_cpu_prediction": fixed_prediction,
        "fp32_cpu_prediction": float_prediction,
        "fpga_prediction": fpga_prediction,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "torch_version": str(torch.__version__),
        "processor": platform.processor(),
        "samples_ms": methods,
        "comparisons": comparisons,
    }

    (output / "benchmark_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    with (output / "benchmark_samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["implementation", "trial", "time_ms"])

        for name, samples in methods.items():
            for trial, milliseconds in enumerate(samples, 1):
                writer.writerow([name, trial, milliseconds])

    print("\nSaved outputs/benchmark_results.json")
    print("Saved outputs/benchmark_samples.csv")


if __name__ == "__main__":
    main()