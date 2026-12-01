<div align="center">
  <img src="docs/assets/banner.jpg" alt="tensorflow-windows-gpu — Native Windows CUDA Builds for TensorFlow 2.22" width="100%">
</div>

<h1 align="center">tensorflow-windows-gpu</h1>

> **Unofficial native Windows GPU builds of TensorFlow (CUDA) — official native Windows GPU support ended after TensorFlow 2.10.**

[![OS](https://img.shields.io/badge/OS-Windows%2010%2F11%20x64-0078D6?logo=windows&logoColor=white)](#compatibility-matrix)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0--rc1-FF6F00?logo=tensorflow&logoColor=white)](#compatibility-matrix)
[![Wheels](https://img.shields.io/badge/Prebuilt%20Wheels-Python%203.11%20%7C%203.12%20%7C%203.13-2EA44F?logo=python&logoColor=white)](#quick-install-prebuilt-wheels)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20%2B%20cuDNN%209.12%2B-76B900?logo=nvidia&logoColor=white)](#compatibility-matrix)
[![Toolchain](https://img.shields.io/badge/Toolchain-LLVM%2022%20clang--cl%20%2B%20nvcc-262D3A)](#architecture-hybrid-clang-cl--nvcc)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## Why This Repo Exists

Upstream TensorFlow dropped native Windows GPU support after **v2.10**, leaving Windows developers either stuck on a 2022 release or forced into **WSL2** (with its filesystem overhead, memory limits, and friction with native Windows apps, DirectX/GUI pipelines, and IDEs).

This fork restores **full native Windows x86_64 CUDA GPU support** on top of modern **TensorFlow 2.22 (`v2.22.0-rc1`)** — including live GPU device registration, Eager & `tf.function` ops, **cuDNN 9**, **XLA GPU JIT (`jit_compile=True`)**, **Keras 3**, and **CUPTI GPU Profiling (`tf.profiler`)** — using a lean, maintainable **hybrid LLVM 22 `clang-cl`/`lld-link` + `nvcc` (MSVC)** toolchain.

---

## Quick Install (Prebuilt Wheels)

Portable multi-GPU wheels (`cp311`, `cp312`, `cp313`) are published on **[GitHub Releases (`v2.22.0-rc1-win-cuda13`)](https://github.com/debsuvra/tensorflow-windows-gpu/releases/tag/v2.22.0-rc1-win-cuda13)**. Each wheel targets **`x86-64-v3`** (AVX2 + FMA, with runtime CPUID dispatch for AVX-512 in oneDNN/XNNPACK/Highway) and embeds native SASS for **Turing (`sm_75`), Ampere (`sm_80`, `sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`)** plus forward-compatible **`compute_120` PTX**.

### Requirements
- **OS:** Windows 10 / 11 x64
- **CPU:** Any x86-64-v3 CPU with AVX2 + FMA (Intel 4th Gen Haswell 2013+ / AMD Zen 1 Ryzen 2017+)
- **GPU & Driver:** NVIDIA GTX 16 / RTX 20 / 30 / 40 / 50 / A100 / H100 (`sm_75`+) with NVIDIA Driver **R580+** (CUDA 13 capable)
- **Runtime:** [Microsoft Visual C++ Redistributable 2015–2022 (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)

### Option 1: One-Command Install with Bundled PyPI CUDA/cuDNN (Recommended)

No manual CUDA Toolkit or cuDNN download required — `[and-cuda]` pulls NVIDIA's official Windows CUDA 13 & cuDNN 9 PyPI packages into your virtual environment, and TensorFlow auto-discovers all DLLs, `ptxas.exe`, and `libdevice.10.bc`:

```powershell
# Create & activate a fresh virtual environment (outside any cloned tensorflow repo)
python -m venv tf_gpu_env
.\tf_gpu_env\Scripts\Activate.ps1

# Python 3.13:
pip install "tensorflow[and-cuda] @ https://github.com/debsuvra/tensorflow-windows-gpu/releases/download/v2.22.0-rc1-win-cuda13/tensorflow-2.22.0rc1-cp313-cp313-win_amd64.whl"

# Python 3.12:
pip install "tensorflow[and-cuda] @ https://github.com/debsuvra/tensorflow-windows-gpu/releases/download/v2.22.0-rc1-win-cuda13/tensorflow-2.22.0rc1-cp312-cp312-win_amd64.whl"

# Python 3.11:
pip install "tensorflow[and-cuda] @ https://github.com/debsuvra/tensorflow-windows-gpu/releases/download/v2.22.0-rc1-win-cuda13/tensorflow-2.22.0rc1-cp311-cp311-win_amd64.whl"
```

*(Works identically with `uv pip install`. If you already have a system CUDA 13.0–13.5 + cuDNN 9.12–9.28 installation, you can drop `[and-cuda]` and install the wheel URL directly with `CUDA_PATH` and `CUDNN_PATH` set.)*

### Verify GPU Execution

```python
import tensorflow as tf

print("TensorFlow:", tf.__version__, "| Built with CUDA:", tf.test.is_built_with_cuda())
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
assert gpus, "No GPU detected!"

with tf.device("/GPU:0"):
    x = tf.random.normal((2048, 2048))
    y = tf.matmul(x, x)
    print("Eager MatMul:", y.device, y.shape)

    @tf.function(jit_compile=True)
    def xla_step(a, b):
        return tf.nn.gelu(tf.matmul(a, b))

    z = xla_step(tf.random.normal((512, 512)), tf.random.normal((512, 512)))
    print("XLA JIT:", z.device, z.shape)

    w = tf.Variable(tf.random.normal((64, 10)))
    opt = tf.optimizers.Adam(1e-2)
    xs, ys = tf.random.normal((256, 64)), tf.random.normal((256, 10))
    for _ in range(3):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(tf.matmul(xs, w) - ys))
        opt.apply_gradients(zip(tape.gradient(loss, [w]), [w]))
    print(f"Training step 3 loss on {loss.device}: {float(loss):.4f}")
```

---

## Verified Native Windows GPU Execution

Running directly on **Windows 11 x64 (no WSL2)** in an interactive Python 3.13 session, with live `nvidia-smi` telemetry:

<div align="center">
  <img src="docs/assets/gpu-benchmark.png" alt="Native Windows 11 Python session on an RTX 5090 running 8192 x 8192 matmuls: 117.2 TFLOPS FP32 (TF32), 231.9 TFLOPS FP16 and 233.4 TFLOPS BF16, with live nvidia-smi power, SM clock and VRAM readings" width="640">
</div>

**8192 × 8192 MatMul throughput (RTX 5090, CUDA 13.5 runtime, cuDNN 9.28.1, native Windows 11):**

| Precision | Portable Wheel (`x86-64-v3`, 6 GPU arches) | Workstation Build (`znver5`, `compute_120`) |
| :--- | ---: | ---: |
| `float32` (TF32) | `9.44 ms` — **116.5 TFLOPS** | `9.38 ms` — **117.2 TFLOPS** |
| `float16` | `4.79 ms` — **229.4 TFLOPS** | `4.74 ms` — **231.9 TFLOPS** |
| `bfloat16` | `4.79 ms` — **229.5 TFLOPS** | `4.71 ms` — **233.4 TFLOPS** |

---

## Compatibility Matrix

| Component | Prebuilt Release Wheels (`win_cuda_clang_release`) | Building from Source (`win_cuda_clang`) |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 x86_64 | Windows 10 / 11 x86_64 (Developer Mode + Long Paths ON) |
| **TensorFlow** | `2.22.0rc1` (branch `r2.22-win-cuda`) | `v2.22.0-rc1` (`r2.22-win-cuda`) |
| **CUDA Runtime** | Built on CUDA `13.0.0` (PTX 9.0); verified with CUDA `13.0`–`13.5` & `[and-cuda]` PyPI wheels | CUDA `13.0`–`13.5` |
| **cuDNN Runtime** | Built on cuDNN `9.12.0`; verified with cuDNN `9.12`–`9.28` & `nvidia-cudnn-cu13` | cuDNN `9.12+` (CUDA 13 archives & standard NVIDIA installers) |
| **GPU** | Native SASS for `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120` + `compute_120` PTX (GTX 16 / RTX 20–50 / A100 / H100) | Any CUDA 13-supported NVIDIA GPU (`HERMETIC_CUDA_COMPUTE_CAPABILITIES`) |
| **CPU** | `x86-64-v3` (AVX2 + FMA; Intel 4th Gen+ / AMD Zen 1+); oneDNN/XNNPACK/Highway still dispatch AVX-512 at runtime | Any x86_64 CPU (pass `/clang:-march=...` or omit for generic x86_64) |
| **Python** | CPython `3.11`, `3.12`, `3.13` (`win_amd64`) | CPython `3.10`–`3.13` (`HERMETIC_PYTHON_VERSION`) |
| **Build Toolchain** | LLVM `22.1.4` + VS 2022 `17.14` (`MSVC 14.44`) + Bazel `7.7.0` | LLVM `22.x` + VS 2022 Build Tools (MSVC v143 + Win10/11 SDK) |

### Feature Parity (Single-GPU Focus)

| Capability | Status | Notes |
| :--- | :---: | :--- |
| Eager & `tf.function` GPU ops (`FP32` / `FP16` / `BF16`) | Supported | cuBLAS / cuBLASLt / cuFFT / cuSOLVER / cuSPARSE |
| cuDNN 9 convolutions, fused attention, backprop | Supported | Dynamically loaded via `cudnn64_<major>.dll` (`9.12`–`9.28+`) |
| XLA GPU JIT (`@tf.function(jit_compile=True)`) | Supported | Auto-discovers `ptxas.exe` & `libdevice.10.bc` from `[and-cuda]` or `CUDA_PATH` |
| Keras 3 training & inference on `/GPU:0` | Supported | Verified end-to-end on `/GPU:0` |
| GPU Profiling (`tf.profiler` / CUPTI) | Supported | Delay-loaded with version-agnostic hook (`cupti64_13.dll` & `cupti64_202*.dll`) |
| NCCL / NVSHMEM multi-GPU collectives | Not available | Linux-only NVIDIA libraries (`--config=nonccl`) |
| CUDA POSIX FD VMM / GPUDirect RDMA | Not available | Linux kernel APIs; cleanly disabled on `_WIN32` |

---

## Architecture: Hybrid `clang-cl` + `nvcc`

```mermaid
flowchart LR
    HostCC["Host C/C++ (.cc, .cpp)"] --> ClangCL["LLVM 22 clang-cl"]
    CudaCU["CUDA Kernels (.cu.cc)"] --> NVCC["CUDA 13.x nvcc + MSVC cl.exe"]
    MLIR["MLIR Kernel Gen"] --> MLIRObj["x86_64-pc-windows-msvc COFF .obj"]
    ClangCL --> Link["lld-link + _pywrap_tensorflow.def"]
    NVCC --> Link
    MLIRObj --> Link
    Link --> Wheel["tensorflow ... win_amd64.whl"]
```

Why hybrid `clang-cl` instead of a pure-MSVC port?

- **Minimal patch surface (~47 files vs. 190+):** Compiling host C++ with `clang-cl` avoids dozens of MSVC C++17 conformance workarounds across LLVM/MLIR, XLA, Riegeli, Protobuf, and XNNPACK while keeping full optimization on hot kernel libraries (`cwise_op`, `fused_batch_norm_op`).
- **Modern `USE_PYWRAP_RULES=True`:** Preserves upstream TensorFlow's modern pywrap architecture and `/MD` CRT linkage without checking in multi-thousand-line `.def` files.
- **Root-cause CUDA/CCCL 3.x fixes:** Fixes the `cuDoubleComplex` 16-byte alignment ICE in 6 lines (preserving parallel CUB/warp reductions), preserves full SFINAE in RAFT `mdspan`, and adds a type-erased CCCL 3.x `compat_async_resource_ref` bridge for RMM.
- **Real Windows runtime GPU discovery:** Fixes `dso_loader.cc` (`64_` DLL naming, mixed CUDA 13/12 majors, and a `/DELAYLOAD` version-agnostic CUPTI hook bridging `cupti64_202*.dll` and `cupti64_13.dll`), `load_library.cc` (`LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`), `cuda_root_path.cc` (`site-packages/nvidia/cu13` + `CUDA_PATH`), `cudnn_api_wrappers.cc` (`GetProcAddress`), `setup.py.tpl` (Windows-compatible `[and-cuda]` extras), and `pywrap_tensorflow.py` (`os.add_dll_directory` + `PATH`).

---

## Building from Source

Want a CPU-specialized (`-march=native`) or single-GPU wheel? You can build directly from source using either `--config=win_cuda_clang` (customizable) or `--config=win_cuda_clang_release` (the exact portable `x86-64-v3` + 6-arch release profile).

### 1. Prerequisites

1. **Windows 10/11 x64** with **Developer Mode ON** (*Settings → System → For developers*, required for Bazel symlinks) and **Win32 Long Paths enabled**:
   ```powershell
   # Run once in an elevated PowerShell
   Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
   git config --global core.longpaths true
   ```
2. **Visual Studio 2022 Build Tools** (*Desktop development with C++*, MSVC v143 + Windows 10/11 SDK).
3. **Git for Windows** (provides `bash.exe` for Bazel genrules) and **Bazelisk** (`bazel.exe`).
4. **CUDA 13.x**, **cuDNN 9.12+ (CUDA 13)**, **LLVM 22 (`clang-cl`, `lld-link`)**, and **Python 3.11–3.13** (an automated portable setup script is provided in [WINDOWS_CUDA_BUILD.md](WINDOWS_CUDA_BUILD.md#step-2-set-up-the-portable-toolchain-ctf)).
5. **Disk & RAM:** ~100 GB free SSD space; 64 GB+ RAM recommended (32 GB works with `--jobs=4`).

### 2. Clone & Build the Wheel

```powershell
git clone --branch r2.22-win-cuda --depth 1 https://github.com/debsuvra/tensorflow-windows-gpu.git C:\repos\tensorflow
cd C:\repos\tensorflow
```

Run Bazel with `--config=win_cuda_clang` (or `--config=win_cuda_clang_release` for portable multi-arch wheels):

```powershell
$env:BAZEL_SH = "C:\Program Files\Git\usr\bin\bash.exe"

bazel --output_user_root=C:/b build --config=win_cuda_clang `
  --repo_env=CUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" `
  --repo_env=CUDNN_PATH="C:/Program Files/NVIDIA/CUDNN/v9.12" `
  --repo_env=HERMETIC_CUDA_VERSION="13.0.0" `
  --repo_env=HERMETIC_CUDNN_VERSION="9.12.0" `
  --repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES="compute_89" `
  --repo_env=HERMETIC_PYTHON_VERSION="3.13" `
  --jobs=8 `
  //tensorflow/tools/pip_package:wheel
```

*(LLVM is auto-detected from `LLVM_PATH` / `TF_LLVM_PATH` / `PATH` / `C:\Program Files\LLVM`. Use a short `--output_user_root` like `C:/b` to avoid Windows path limits. You can also save your machine-specific flags in gitignored `.bazelrc.user` — see [WINDOWS_CUDA_BUILD.md](WINDOWS_CUDA_BUILD.md) for full details, CPU `-march` options, and troubleshooting.)*

The built wheel is written to:
```text
bazel-bin\tensorflow\tools\pip_package\wheel_house\tensorflow-*.whl
```

Install locally with `pip install "<wheel>[and-cuda]"` (or bare `pip install <wheel>` with `CUDA_PATH` and `CUDNN_PATH` set), then run the verification snippet in [Quick Install](#verify-gpu-execution).

For the full end-to-end walkthrough — including an automated portable toolchain downloader (`setup_toolchain.ps1`), CPU/GPU/RAM flag tables, `.bazelrc.user` setup, benchmark scripts, and a technical breakdown of every patch — see **[WINDOWS_CUDA_BUILD.md](WINDOWS_CUDA_BUILD.md)**.

---

## Known Limitations

- **CUDA 13.x required:** Supports CUDA `13.0`–`13.5` (CCCL 3.x); will not build against CUDA 12.x (CCCL 2.x).
- **LLVM 22 recommended:** `_pywrap_tensorflow.def` includes a COFF weak-external export alias tuned for LLVM 22 + Abseil `lts_20260526`; older LLVM major versions (19–21) are untested.
- **No NCCL / multi-GPU collectives:** Built with `--config=nonccl` (NVIDIA does not ship native Windows NCCL). Single-GPU and host-coordinated setups work normally.
- **Python wheel target only:** Standalone `tensorflow_cc.dll` / C++ SDK packaging is not currently configured.
- **Runtime DLL discovery:** Installing with `[and-cuda]` automatically provides and discovers CUDA 13 + cuDNN 9 DLLs and `ptxas`/`libdevice` inside your venv. If you install the bare wheel without `[and-cuda]`, TensorFlow discovers system installs via `TF_CUDA_DLL_DIRECTORIES`, `LOCAL_CUDA_PATH`/`CUDA_PATH`, and `LOCAL_CUDNN_PATH`/`CUDNN_PATH`.
- **Linker flag:** `win_cuda_clang` passes `--linkopt=/FORCE:MULTIPLE` to reconcile benign COMDAT duplicates across the `clang-cl` / `nvcc(cl.exe)` object boundary.
- **`configure.py`:** Bypass `configure.py` and invoke Bazel directly with `--config=win_cuda_clang` (or `--config=win_cuda_clang_release`).

---

## Reporting Issues

When opening an issue on [GitHub Issues](https://github.com/debsuvra/tensorflow-windows-gpu/issues), please include:

1. **Hardware & OS:** Windows version (`winver`), CPU model, GPU model, and `nvidia-smi` output.
2. **Toolchain versions:** CUDA, cuDNN, LLVM (`clang-cl --version`), VS Build Tools / MSVC version, Python version, and Bazel version.
3. **Exact command & log:** Your full `bazel` invocation (or runtime env vars `CUDA_PATH` / `CUDNN_PATH`) plus the complete error message / traceback.

---

## Upstream Attribution & License

This repository is an unofficial fork of [tensorflow/tensorflow](https://github.com/tensorflow/tensorflow) based on tag `v2.22.0-rc1` (`d1977008`) and is distributed under the same **[Apache License 2.0](LICENSE)**. All TensorFlow trademarks and upstream code belong to their respective authors.
