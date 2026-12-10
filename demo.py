import argparse
import os
import time
from pathlib import Path

from PIL import Image, ImageOps


class JTAGClient:
    def __init__(self, link):
        self.link = link
        self.pending = bytearray()

    def write_all(self, data, timeout=5.0):
        offset = 0
        deadline = time.monotonic() + timeout

        while offset < len(data):
            if time.monotonic() > deadline:
                raise TimeoutError("JTAG write timed out")

            count = self.link.write(data[offset:])

            # The installed older wrapper returns None.
            # Each request is small and followed by a checked response.
            if count is None:
                return

            if count < 0 or count > len(data) - offset:
                raise RuntimeError(f"Invalid write result: {count}")

            offset += count

            if count == 0:
                time.sleep(0.005)

    def read_exact(self, count, timeout=5.0):
        deadline = time.monotonic() + timeout

        while len(self.pending) < count:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Waiting for {count} bytes; "
                    f"buffer contains {self.pending.hex(' ')}"
                )

            data = self.link.read()

            if data:
                self.pending.extend(data)
            else:
                time.sleep(0.002)

        result = bytes(self.pending[:count])
        del self.pending[:count]
        return result

    def expect(self, expected):
        received = self.read_exact(len(expected))

        if received != expected:
            raise RuntimeError(
                f"Expected {expected!r}, received {received!r}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert a dark digit on a light background",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    with Image.open(args.image) as original:
        image = original.convert("L")

    if args.invert:
        image = ImageOps.invert(image)

    if image.size != (28, 28):
        image = image.resize(
            (28, 28), Image.Resampling.LANCZOS
        )

    pixels = image.tobytes()
    assert len(pixels) == 784

    output = Path(__file__).resolve().parent / "outputs"
    output.mkdir(exist_ok=True)
    image.save(output / "last_input.png")

    quartus = Path(r"C:\intelFPGA_lite\16.1\quartus")
    dll_folder = quartus / "bin64"

    os.environ["QUARTUS_ROOTDIR"] = str(quartus)
    os.environ["PATH"] = (
        str(dll_folder) + os.pathsep + os.environ["PATH"]
    )
    dll_handle = os.add_dll_directory(str(dll_folder))

    import intel_jtag_uart

    link = intel_jtag_uart.intel_jtag_uart()

    try:
        # Drain stale output before beginning a new transaction.
        deadline = time.monotonic() + 0.3
        while time.monotonic() < deadline:
            link.read()
            time.sleep(0.01)

        client = JTAGClient(link)

        # Verify that the image-controller design is programmed.
        client.write_all(b"P")
        client.expect(b"K")
        print("FPGA connected")

        start = time.perf_counter()

        client.write_all(b"I")
        client.expect(b"R")

        for offset in range(0, len(pixels), 32):
            client.write_all(pixels[offset:offset + 32])
            client.expect(b"A")

        packet = client.read_exact(8)

        if packet[0] != ord("D"):
            raise RuntimeError(
                f"Invalid result packet: {packet.hex(' ')}"
            )

        prediction = packet[1]
        cycles = int.from_bytes(packet[2:6], "little")
        received_checksum = int.from_bytes(
            packet[6:8], "little"
        )
        expected_checksum = sum(pixels) & 0xFFFF

        if received_checksum != expected_checksum:
            raise RuntimeError(
                "Input checksum mismatch: "
                f"FPGA={received_checksum}, "
                f"laptop={expected_checksum}"
            )

        if not 0 <= prediction <= 9:
            raise RuntimeError(
                f"Invalid prediction: {prediction}"
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        inference_ms = cycles / 50_000.0

        print(f"Image: {args.image}")
        print("Uploaded: 784 pixels")
        print("Input checksum: MATCH")
        print(f"FPGA prediction: {prediction}")
        print(f"Inference cycles: {cycles}")
        print(f"Inference time at 50 MHz: {inference_ms:.4f} ms")
        print(f"Upload + inference + response: {elapsed_ms:.2f} ms")
        print("Saved transmitted image: outputs/last_input.png")

    finally:
        link.close()


if __name__ == "__main__":
    main()