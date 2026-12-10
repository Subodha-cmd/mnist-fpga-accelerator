from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


ROOT = Path(__file__).resolve().parent


class FixedCNN:
    def __init__(self):
        with np.load(
            ROOT / "exports" / "parameters_fixed.npz"
        ) as archive:
            self.parameters = {
                name: archive[name].astype(np.int64)
                for name in archive.files
            }

    @staticmethod
    def convolution(x, weight, bias):
        # Windows: batch, input channel, y, x, kernel y, kernel x.
        windows = sliding_window_view(
            x, (5, 5), axis=(2, 3)
        )

        # Integer cross-correlation, matching PyTorch Conv2d.
        accumulator = np.einsum(
            "ncyxij,ocij->noyx",
            windows,
            weight,
            optimize=True,
        )

        accumulator += bias[None, :, None, None]

        # Check that the proposed hardware accumulator is sufficient.
        if (
            accumulator.min() < -(1 << 39)
            or accumulator.max() > (1 << 39) - 1
        ):
            raise OverflowError("40-bit accumulator overflow")

        # Signed arithmetic shift: negative values round downward.
        shifted = np.right_shift(accumulator, 8)

        saturation_count = int(
            np.count_nonzero(
                (shifted < -32768) | (shifted > 32767)
            )
        )

        output = np.clip(shifted, -32768, 32767)

        return output, saturation_count

    @staticmethod
    def pool_relu(x):
        batch, channels, height, width = x.shape

        pooled = x.reshape(
            batch,
            channels,
            height // 2,
            2,
            width // 2,
            2,
        ).max(axis=(3, 5))

        return np.maximum(pooled, 0)

    def forward(self, pixels):
        # pixels: uint8 array [batch, 28, 28].
        pixels = np.asarray(pixels)

        if (
            pixels.dtype != np.uint8
            or pixels.ndim != 3
            or pixels.shape[1:] != (28, 28)
        ):
            raise ValueError(
                "Expected uint8 images shaped [batch, 28, 28]"
            )

        # Integer equivalent of round(pixel * 256 / 255).
        x = (
            pixels.astype(np.int64) * 256 + 127
        ) // 255
        x = x[:, None, :, :]

        p = self.parameters

        conv1, sat1 = self.convolution(
            x, p["conv1_weight"], p["conv1_bias"]
        )
        pool1 = self.pool_relu(conv1)

        conv2, sat2 = self.convolution(
            pool1, p["conv2_weight"], p["conv2_bias"]
        )
        pool2 = self.pool_relu(conv2)

        flat = pool2.reshape(pixels.shape[0], 48)

        scores = (
            flat @ p["fc_weight"].T
            + p["fc_bias"][None, :]
        )

        if (
            scores.min() < -(1 << 39)
            or scores.max() > (1 << 39) - 1
        ):
            raise OverflowError("40-bit FC accumulator overflow")

        return {
            "input_q8": x,
            "conv1": conv1,
            "pool1": pool1,
            "conv2": conv2,
            "pool2": pool2,
            "scores": scores,
            "prediction": scores.argmax(axis=1),
            "saturations": sat1 + sat2,
        }