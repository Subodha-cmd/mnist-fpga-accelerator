import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import MNISTCNN


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
SEED = 42


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch-size and threads must be positive")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Limit CPU use on the laptop.
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    model = MNISTCNN()
    parameter_count = sum(p.numel() for p in model.parameters())

    print(model, flush=True)
    print(f"\nParameters: {parameter_count}", flush=True)
    assert parameter_count == 796

    for name, parameter in model.named_parameters():
        print(f"  {name}: {tuple(parameter.shape)}", flush=True)

    # ToTensor converts pixels from 0..255 to floating point 0..1.
    # No additional mean/std normalization is applied.
    transform = transforms.ToTensor()

    print("\nDownloading/loading MNIST...", flush=True)

    full_train = datasets.MNIST(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transform,
    )

    test_data = datasets.MNIST(
        root=str(ROOT / "data"),
        train=False,
        download=True,
        transform=transform,
    )

    train_data, validation_data = random_split(
        full_train,
        [55000, 5000],
        generator=torch.Generator().manual_seed(SEED),
    )

    # No worker subprocesses: simpler on Windows and lower memory use.
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    print(
        "Train: 55000 | Validation: 5000 | Test: 10000",
        flush=True,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    best_validation = -1.0
    best_epoch = 0
    history = []
    checkpoint_path = OUTPUT / "cnn_best.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.perf_counter()

        loss_sum = 0.0
        correct = 0
        total = 0

        for batch_number, (images, labels) in enumerate(
            train_loader, start=1
        ):
            optimizer.zero_grad(set_to_none=True)

            scores = model(images)
            loss = criterion(scores, labels)

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            correct += (
                scores.detach().argmax(dim=1) == labels
            ).sum().item()
            total += batch_size

            if batch_number % 100 == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"batch {batch_number}/{len(train_loader)}",
                    flush=True,
                )

        train_loss = loss_sum / total
        train_accuracy = 100.0 * correct / total
        validation_accuracy = evaluate(model, validation_loader)
        seconds = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_accuracy": validation_accuracy,
            "seconds": seconds,
        }
        history.append(row)

        with (OUTPUT / "training_log.csv").open(
            "w", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(row.keys())
            )
            writer.writeheader()
            writer.writerows(history)

        if validation_accuracy > best_validation:
            best_validation = validation_accuracy
            best_epoch = epoch

            # Save tensors and metadata, rather than a pickled model object.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy": validation_accuracy,
                    "seed": SEED,
                    "parameter_count": parameter_count,
                    "input_preprocessing": "grayscale_uint8_div_255",
                },
                checkpoint_path,
            )
            saved = " | BEST SAVED"
        else:
            saved = ""

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"loss={train_loss:.4f} | "
            f"train={train_accuracy:.2f}% | "
            f"val={validation_accuracy:.2f}% | "
            f"time={seconds:.1f}s{saved}",
            flush=True,
        )

    # Select using validation accuracy, then evaluate the test set.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_accuracy = evaluate(model, test_loader)

    results = {
        "parameters": parameter_count,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation,
        "test_accuracy": test_accuracy,
        "seed": SEED,
    }

    (OUTPUT / "metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETE", flush=True)
    print(f"Best epoch: {best_epoch}", flush=True)
    print(f"Validation accuracy: {best_validation:.2f}%", flush=True)
    print(f"Test accuracy: {test_accuracy:.2f}%", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)


if __name__ == "__main__":
    main()