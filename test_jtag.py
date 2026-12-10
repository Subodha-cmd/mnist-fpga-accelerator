import os
import time
from pathlib import Path

quartus = Path(r"C:\intelFPGA_lite\16.1\quartus")
dll_folder = quartus / "bin64"

if not dll_folder.is_dir():
    raise SystemExit(f"Missing Quartus DLL folder: {dll_folder}")

os.environ["QUARTUS_ROOTDIR"] = str(quartus)
os.environ["PATH"] = (
    str(dll_folder) + os.pathsep + os.environ["PATH"]
)

dll_handle = os.add_dll_directory(str(dll_folder))

import intel_jtag_uart

link = intel_jtag_uart.intel_jtag_uart()

try:
    # Discard any echoes left from the previous attempt.
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        link.read()
        time.sleep(0.01)

    payload = bytes([0x00, 0x07, 0x37, 0x7F, 0x80, 0xFF])
    received = bytearray()

    for value in payload:
        count = link.write(bytes([value]))

        # Older versions return None.
        # Newer versions return the number of bytes accepted.
        if count is not None and count != 1:
            raise RuntimeError(
                f"Byte 0x{value:02x} was not accepted: {count}"
            )

        echo = bytearray()
        deadline = time.monotonic() + 5.0

        while not echo:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"No echo for byte 0x{value:02x}"
                )

            echo.extend(link.read())
            time.sleep(0.005)

        if bytes(echo) != bytes([value]):
            raise RuntimeError(
                f"Expected {value:02x}, "
                f"received {bytes(echo).hex(' ')}"
            )

        received.extend(echo)
        print(f"PASS: sent {value:02x}, received {echo[0]:02x}")

    print("\nSent:    ", payload.hex(" "))
    print("Received:", bytes(received).hex(" "))
    print("BINARY JTAG TEST PASSED")

finally:
    link.close()