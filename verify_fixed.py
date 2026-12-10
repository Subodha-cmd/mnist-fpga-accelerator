import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import MNIST

from fixed_model import FixedCNN
from model import MNISTCNN


ROOT = Path(__file__).resolve().parent


def write_hex(path, array, bits):
    mask = (1 << bits) - 1
    digits = bits // 4

    with path.open("w", encoding="ascii") as file:
        for value in array.ravel(order="C"):
            file.write(
                f"{int(value) & mask:0{digits}x}\n"
            )


def main():
    torch.set_num_threads(2)

    dataset = MNIST(
        root=str(ROOT / "data"),
        train=False,
        download=False,
    )

    pixels = dataset.data.numpy()
    labels = dataset.targets.numpy()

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

    fixed_model = FixedCNN()

    total = len(labels)
    batch_size = 64

    float_correct = 0
    fixed_correct = 0
    agreements = 0
    saturations = 0

    print(f"Checking all {total} MNIST test images...", flush=True)

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)

            batch_pixels = pixels[start:end]
            batch_labels = labels[start:end]

            float_input = (
                torch.from_numpy(batch_pixels.copy())
                .float()
                .unsqueeze(1)
                / 255.0
            )

            float_predictions = (
                float_model(float_input)
                .argmax(dim=1)
                .numpy()
            )

            fixed_result = fixed_model.forward(batch_pixels)
            fixed_predictions = fixed_result["prediction"]

            float_correct += int(
                np.count_nonzero(
                    float_predictions == batch_labels
                )
            )
            fixed_correct += int(
                np.count_nonzero(
                    fixed_predictions == batch_labels
                )
            )
            agreements += int(
                np.count_nonzero(
                    fixed_predictions == float_predictions
                )
            )
            saturations += fixed_result["saturations"]

            if end % 1024 == 0 or end == total:
                print(f"Checked {end}/{total}", flush=True)

    results = {
        "test_images": total,
        "float_accuracy": 100.0 * float_correct / total,
        "fixed_accuracy": 100.0 * fixed_correct / total,
        "prediction_agreement": 100.0 * agreements / total,
        "convolution_saturations": saturations,
    }

    results["accuracy_change_percentage_points"] = (
        results["fixed_accuracy"] - results["float_accuracy"]
    )

    (ROOT / "outputs" / "fixed_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # Export the first test image of each true class.
    # Selection does not depend on whether it was classified correctly.
    vectors = ROOT / "vectors"
    vectors.mkdir(exist_ok=True)

    for digit in range(10):
        index = int(np.flatnonzero(labels == digit)[0])
        image = pixels[index]
        result = fixed_model.forward(image[None, :, :])

        folder = vectors / f"digit_{digit}"
        folder.mkdir(exist_ok=True)

        Image.fromarray(image).save(folder / "image.png")

        write_hex(folder / "pixels.mem", image, 8)

        for stage in (
            "input_q8", "conv1", "pool1", "conv2", "pool2"
        ):
            write_hex(
                folder / f"{stage}.mem",
                result[stage][0],
                16,
            )

        write_hex(
            folder / "scores.mem",
            result["scores"][0],
            40,
        )

        expected = {
            "test_index": index,
            "true_label": digit,
            "fixed_prediction": int(
                result["prediction"][0]
            ),
            "scores": [
                int(value) for value in result["scores"][0]
            ],
            "convolution_saturations": result["saturations"],
        }

        (folder / "expected.json").write_text(
            json.dumps(expected, indent=2),
            encoding="utf-8",
        )

    print("\nFIXED-POINT VALIDATION COMPLETE")
    print(f"Float accuracy: {results['float_accuracy']:.2f}%")
    print(f"Fixed accuracy: {results['fixed_accuracy']:.2f}%")
    print(
        "Accuracy change: "
        f"{results['accuracy_change_percentage_points']:+.2f} "
        "percentage points"
    )
    print(
        "Prediction agreement: "
        f"{results['prediction_agreement']:.2f}%"
    )
    print(f"Convolution saturations: {saturations}")
    print("Saved testbench vectors for digits 0 through 9.")


if __name__ == "__main__":
    main()