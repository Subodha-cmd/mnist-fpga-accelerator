import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import MNISTCNN


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "cnn_best.pth"
EXPORT = ROOT / "exports"

FRACTION_BITS = 8
SCALE = 1 << FRACTION_BITS


def quantize(array, scale, bits):
    # Round to nearest; ties to even.
    rounded = np.rint(array.astype(np.float64) * scale)

    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1

    # Do not silently clip parameters.
    if np.any(rounded < minimum) or np.any(rounded > maximum):
        raise ValueError(
            f"Parameter exceeds signed {bits}-bit range"
        )

    dtype = np.int16 if bits == 16 else np.int32
    return rounded.astype(dtype)


def write_mem(path, values, bits):
    mask = (1 << bits) - 1
    hex_digits = bits // 4

    # C order: the last array dimension changes fastest.
    with path.open("w", encoding="ascii") as file:
        for value in values.ravel(order="C"):
            encoded = int(value) & mask
            file.write(f"{encoded:0{hex_digits}x}\n")


def main():
    EXPORT.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model = MNISTCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    float_parameters = {}
    integer_parameters = {}

    metadata = {
        "checkpoint_sha256": hashlib.sha256(
            CHECKPOINT.read_bytes()
        ).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "fraction_bits": FRACTION_BITS,
        "weight_scale": SCALE,
        "activation_scale": SCALE,
        "bias_scale": SCALE * SCALE,
        "weight_bits": 16,
        "activation_bits": 16,
        "bias_bits": 32,
        "accumulator_bits": 40,
        "parameter_rounding": "nearest_ties_to_even",
        "weight_order": "output_channel,input_channel,kernel_y,kernel_x",
        "fc_order": "output_class,input_feature",
        "flatten_order": "channel,y,x",
        "parameters": {},
    }

    total = 0

    for name, tensor in model.named_parameters():
        values = tensor.detach().cpu().numpy().copy()
        file_name = name.replace(".", "_")

        is_bias = name.endswith(".bias")
        bits = 32 if is_bias else 16
        scale = SCALE * SCALE if is_bias else SCALE

        quantized = quantize(values, scale, bits)

        float_parameters[file_name] = values
        integer_parameters[file_name] = quantized

        write_mem(
            EXPORT / f"{file_name}.mem",
            quantized,
            bits,
        )

        total += values.size

        metadata["parameters"][file_name] = {
            "shape": list(values.shape),
            "count": int(values.size),
            "bits": bits,
            "scale": scale,
            "float_min": float(values.min()),
            "float_max": float(values.max()),
            "integer_min": int(quantized.min()),
            "integer_max": int(quantized.max()),
        }

        print(
            f"{file_name:14s} "
            f"shape={str(tuple(values.shape)):16s} "
            f"count={values.size:3d} "
            f"integer range=[{quantized.min()}, "
            f"{quantized.max()}]"
        )

    assert total == 796, f"Unexpected parameter count: {total}"

    metadata["total_parameters"] = total

    np.savez(
        EXPORT / "parameters_float.npz",
        **float_parameters,
    )

    np.savez(
        EXPORT / "parameters_fixed.npz",
        **integer_parameters,
    )

    (EXPORT / "format.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"\nTotal parameters: {total}")
    print(f"Export folder: {EXPORT}")
    print("EXPORT COMPLETE")


if __name__ == "__main__":
    main()