\# MNIST CNN FPGA Accelerator



A standalone fixed-point CNN inference implementation for the

Terasic DE2-115 FPGA board.



A Python command selects an image, sends its 784 pixels to the FPGA

through USB-Blaster/JTAG UART, and receives the predicted digit,

inference cycle count and input checksum.



All CNN inference runs in FPGA RTL. No soft CPU is used.



\## Demonstrated operation



```powershell

python demo.py --image vectors\\digit\_7\\image.png

```



Example hardware result:



```text

FPGA connected

Uploaded: 784 pixels

Input checksum: MATCH

FPGA prediction: 7

Inference cycles: 126760

Inference time at 50 MHz: 2.5352 ms

```



Images 7 and 2 were successfully uploaded and classified on the

physical FPGA without reprogramming between images.



\## Hardware and software



\- Board: Terasic DE2-115

\- FPGA: Cyclone IV E EP4CE115F29C7

\- FPGA clock: 50 MHz

\- Implementation tools: Quartus Prime Lite 16.1 and Qsys

\- RTL simulator: ModelSim Intel FPGA Starter Edition 10.5b

\- Host: Windows, Python 3.12 and PowerShell

\- Python libraries: PyTorch CPU, torchvision, NumPy, Pillow,

&#x20; intel\_jtag\_uart

\- Connection: USB-Blaster using an Intel JTAG UART peripheral



Python package versions are recorded in `requirements.txt`.



\## CNN architecture



The model is trained from scratch on MNIST and contains

796 trainable parameters.



| Stage | Operation | Output shape |

|---|---|---|

| Input | Grayscale image | 1 × 28 × 28 |

| Conv1 | 3 filters, 5 × 5, stride 1, no padding | 3 × 24 × 24 |

| Pool1 + ReLU | 2 × 2 max pooling and ReLU | 3 × 12 × 12 |

| Conv2 | 3 filters spanning 3 channels, 5 × 5 | 3 × 8 × 8 |

| Pool2 + ReLU | 2 × 2 max pooling and ReLU | 3 × 4 × 4 |

| Flatten | Channel, row, column order | 48 |

| Fully connected | 48 inputs, 10 outputs | 10 |

| Argmax | Largest signed score | Digit 0–9 |



The network performs 58,080 multiplications per image.



\## Fixed-point arithmetic



| Quantity | Format |

|---|---|

| Input and intermediate activations | Signed 16-bit, scale 256 |

| Weights | Signed 16-bit, scale 256 |

| Biases | Signed 32-bit, scale 65536 |

| Accumulators and final scores | Signed 40-bit |



\- Pixels are converted using `round(pixel × 256 / 255)`.

\- Parameters use round-to-nearest with ties to even.

\- Convolution accumulates products and bias, shifts right by 8,

&#x20; and saturates to signed 16-bit.

\- Negative arithmetic shifts round downward.

\- Pooling selects the maximum of four values and zero.

\- Fully connected scores retain their full accumulator precision.

\- Argmax selects the first class if scores tie.

\- Softmax is unnecessary for selecting the largest score.



\## Project structure



| Path | Purpose |

|---|---|

| `model.py` | Floating-point CNN architecture |

| `train.py` | Training and evaluation |

| `export\_params.py` | Parameter quantization and export |

| `fixed\_model.py` | Integer reference implementation |

| `verify\_fixed.py` | Fixed-point evaluation and vector generation |

| `demo.py` | Image upload and FPGA prediction |

| `benchmark.py` | CPU and FPGA timing comparison |

| `test\_jtag.py` | Binary JTAG echo test |

| `rtl/` | Synthesizable CNN and interface modules |

| `sim/` | Self-checking testbenches and waveform setup |

| `exports/` | Floating-point and quantized parameters |

| `vectors/` | Sample images and layer reference values |

| `inputs/` | Optional custom input images |

| `outputs/` | Selected checkpoints and measured results |

| `jtag\_link.qsys` | JTAG UART system configuration |

| `cnn\_fpga.qpf` | Quartus project |

| `de2\_115\_cnn\_top.qsf` | Active Quartus revision settings |

| `cnn\_fpga.sdc` | Clock constraints |



The final laptop-controlled top-level module is

`de2\_cnn\_jtag\_top`. Earlier stored-image and echo top levels are

retained as development checkpoints.



\## Python setup



Run from the project root:



```powershell

py -3.12 -m venv .venv

.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

```



The JTAG scripts currently use this Quartus installation:



```text

C:\\intelFPGA\_lite\\16.1\\quartus

```



Update that path in the scripts if Quartus is installed elsewhere.

Python and the Quartus native libraries must have matching

architectures.



Close `nios2-terminal` before using the Python JTAG client.



\## Reproduce training and parameter export



The included checkpoint and exported parameters can be used directly.

To train a new model:



```powershell

.\\.venv\\Scripts\\python.exe train.py --epochs 8 --threads 2

.\\.venv\\Scripts\\python.exe export\_params.py

.\\.venv\\Scripts\\python.exe verify\_fixed.py

```



Training uses a seeded split of 55,000 training and 5,000 validation

images. The separate 10,000-image test set is evaluated after model

selection.



Retraining or exporting new weights requires regenerating reference

vectors, rerunning RTL verification and rebuilding the FPGA design.



\## RTL simulation



Launch ModelSim from the project root, then run:



```tcl

vlib work

vlog rtl/mac16\_acc40.v rtl/conv\_layer.v rtl/pool\_relu.v rtl/fc\_layer.v rtl/cnn\_core.v

vlog -sv sim/tb\_cnn\_core.sv

vsim work.tb\_cnn\_core

run -all

```



Expected completion:



```text

FULL CNN PASSED: 10 images, 100 matching scores

```



For the single-image waveform demonstration:



```tcl

quit -sim

vlog -sv sim/tb\_cnn\_demo.sv

vsim -voptargs=+acc work.tb\_cnn\_demo

```



`tb\_cnn\_demo` defaults to image 7. Its display signals include the

input label, expected prediction, processing stage, final prediction,

completion status and cycle count.



\## Build and program the FPGA



1\. Open `cnn\_fpga.qpf` in Quartus Prime Lite 16.1.

2\. Confirm the FPGA device is `EP4CE115F29C7`.

3\. Open `jtag\_link.qsys` in Qsys.

4\. Generate Verilog synthesis HDL. This recreates the generated

&#x20;  `jtag\_link/` directory.

5\. Confirm the active QSF references

&#x20;  `jtag\_link/synthesis/jtag\_link.qip`.

6\. Confirm the top-level entity is `de2\_cnn\_jtag\_top`.

7\. Compile and inspect the timing results.

8\. Connect board power and USB-Blaster.

9\. Program the latest generated

&#x20;  `output\_files/de2\_115\_cnn\_top.sof`.



The `.sof` filename follows the revision name, not the top-level

module name.



The FPGA configuration is volatile. Reload the `.sof` after powering

the board off. Training and compilation are unnecessary for each use

of an unchanged design.



\## Predict an image



Included reference image:



```powershell

.\\.venv\\Scripts\\python.exe demo.py --image vectors\\digit\_7\\image.png

```



Custom image:



```powershell

.\\.venv\\Scripts\\python.exe demo.py --image inputs\\my\_digit.png

```



For a dark digit on a light background:



```powershell

.\\.venv\\Scripts\\python.exe demo.py --image inputs\\my\_digit.png --invert

```



The script converts the image to grayscale and resizes it to 28 × 28.

It does not automatically crop or centre photographs. Use one centred

handwritten digit with a plain background and some margin.



`outputs/last\_input.png` shows the exact image transmitted.



The transfer uses 32-byte chunks with acknowledgements. The FPGA

returns its prediction, a cycle count and a 16-bit sum of the received

pixels.



\### Final-design LED indicators



\- `LEDR\[3:0]`: predicted digit in binary.

\- `LEDG0`: inference completed.

\- `LEDG1`: all 784 image pixels received.



\## Verification results



| Check | Result |

|---|---|

| Floating-point Python accuracy | 95.35% on 10,000 test images |

| Fixed-point Python accuracy | 95.41% on 10,000 test images |

| Float/fixed prediction agreement | 99.78% |

| Convolution saturation events | 0 on the evaluated test set |

| Complete CNN RTL verification | 10 images, all 100 scores matched |

| Live FPGA examples | Images 7 and 2 classified correctly |

| Inference cycle count | 126,760 cycles |



The selected reference image labelled 3 is predicted as 5 by both

the fixed-point reference and RTL. This is a model error, not an RTL

mismatch.



The 95.41% accuracy is a Python reference result. It is not a

10,000-image physical-FPGA accuracy measurement.



\## Performance benchmark



```powershell

.\\.venv\\Scripts\\python.exe benchmark.py --image vectors\\digit\_7\\image.png

```



Measured batch-size-one results for image 7, using a CPU thread

setting of 2, 20 CPU warm-up runs, 100 CPU measurements and

3 FPGA transactions:



| Implementation | Minimum time | Median time |

|---|---:|---:|

| NumPy fixed-point CPU | 0.6041 ms | 0.8056 ms |

| PyTorch FP32 CPU | 0.5460 ms | 0.6260 ms |

| FPGA computation at 50 MHz | 2.5352 ms | 2.5352 ms |

| FPGA upload + computation + response | 2844.0528 ms | 2850.7140 ms |



FPGA computation time is derived from the returned hardware cycle

count. Transaction time is measured on the host.



This implementation does not outperform the measured laptop:

PyTorch computation is approximately 4.05 times faster.



The RTL prioritizes a small sequential implementation. Future

performance improvements require greater MAC parallelism and a

lower-overhead communication protocol.



Raw measurements are retained in:



\- `outputs/benchmark\_results.json`

\- `outputs/benchmark\_samples.csv`



\## Reproducibility notes



\- Run scripts and simulations from the project root.

\- Keep the checkpoint, exported weights and reference vectors together.

\- Generated datasets, Quartus databases and simulator work libraries

&#x20; are excluded from Git.

\- Regenerate JTAG UART HDL before compiling a fresh clone.

\- The current implementation has no RISC-V or other soft CPU.

