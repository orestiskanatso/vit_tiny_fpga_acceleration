# FPGA Acceleration of ViT-Tiny on Xilinx KV260

Code accompanying the thesis *"Επιτάχυνση Μετασχηματιστών Τεχνητής Νοημοσύνης σε
πλατφόρμες υλικού FPGA"* (Orestis Kanatsos, 20387080, ΠΑΔΑ — Τμήμα Η&ΗΜ).

FPGA acceleration of a ViT-Tiny (DeiT-Tiny) Vision Transformer on the Xilinx
**KV260 SOM** (XCK26, Zynq UltraScale+ ZU5EV). Four HLS kernels were designed
and synthesized (`gemm_accel`, `gemm_accel_int4`, `layernorm_accel`,
`attention_accel`), targeting the model's largest CPU hotspots (linear ops
42% + layer_norm 37% + attention, see [VIT_PROFILING_SUMMARY.md](VIT_PROFILING_SUMMARY.md)).

**The system actually deployed and validated on real KV260 hardware is
single-kernel: `gemm_accel_int4` only**, running at **220 MHz**. The earlier
3-kernel INT8 design (`gemm_accel` + `layernorm_accel` + `attention_accel` @
250 MHz) was synthesized and implemented successfully in Vivado but was never
flashed as the final system — it is kept here as an earlier design
exploration. LayerNorm, Attention, and Q/K/V/softmax/residuals all run on the
ARM PS (Python/NumPy) in the deployed system, not as dedicated FPGA IP.

Toolchain: **Vitis HLS 2024.2** + **Vivado 2024.2**.

This repository contains only source code (HLS kernels, testbenches, Tcl
build scripts, and the Python deployment/quantization/profiling pipeline) —
not the multi-gigabyte generated Vivado/HLS project directories (synthesis
caches, simulation waveforms, IP packaging). Generated exports (`.xo`,
IP `.zip`, HLS solution folders) can be reproduced with the Tcl scripts below.

## Repository Layout

```
hls_kernels/            HLS kernel sources + testbenches + Tcl synthesis scripts
  gemm_accel/            INT8 baseline GEMM kernel
  gemm_accel_int4/       INT4 GEMM kernel (the one actually deployed)
  layernorm_accel/       LayerNorm kernel
  attention_accel/       Fused QKV + softmax + attention kernel
vivado/                  Vivado block-design build scripts (Tcl)
  vit_accel/              earlier 3-kernel INT8 build @ 250 MHz (superseded)
  vit_accel_int4/         first INT4-only attempt @ 250 MHz (failed timing closure)
  vit_accel_int4_v2/      final deployed INT4-only build @ 220 MHz
deploy/                  KV260 (PYNQ) deployment driver + final bitstream
quantization/            Weight export / INT4 quantization / activation-range calibration
profiling/               CPU/GPU baseline profiling (torch.profiler) used to pick GEMM/LayerNorm/Attention as acceleration targets
VIT_PROFILING_SUMMARY.md CPU hotspot profiling summary that motivated kernel selection
```

## HLS kernels (`hls_kernels/`)

Each kernel folder is a self-contained Vitis HLS source set — run its Tcl
script from inside that folder:

```
call C:\Xilinx\Vitis_HLS\2024.2\settings64.bat
cd hls_kernels\gemm_accel
vitis_hls -f run_hls.tcl -tclargs sim         # C simulation
vitis_hls -f run_hls.tcl -tclargs syn         # C synthesis
vitis_hls -f run_hls.tcl -tclargs cosim       # co-simulation (auto-swaps to minimal TB)
vitis_hls -f run_hls.tcl -tclargs export_both # export .xo + Vivado IP zip
vitis_hls -f run_hls.tcl -tclargs all         # sim + syn + export both
```

The same actions apply to `run_hls_int4.tcl`, `run_hls_layernorm.tcl`, and
`run_hls_attention.tcl` in their respective folders.

- **`gemm_accel`** — INT8 baseline. `ap_fixed<16,6>` data/weights, `ap_fixed<40,20>`
  accumulator. Tile 32×64×32, `STORE_WIDTH=8`. 540 DSPs / 94,775 LUTs (80%) at
  synthesis. 6/6 C-sim PASS, co-sim PASS.
- **`gemm_accel_int4`** — INT4 upgrade, the kernel actually deployed to hardware.
  `ap_int<4>` data/weights, `ap_int<16>` accumulator, `ap_int<8>` output.
  Tile 32×128×32, direct INT4×INT4 MACs (no DSP packing — rejected after LUT
  overhead analysis). 727 DSPs / 108,968 LUTs (93%). 6/6 C-sim PASS, co-sim PASS.
- **`layernorm_accel`** — two-pass (mean → variance) LayerNorm, `PE_D=16`.
  20 BRAM (6%) / 285 DSP (22%). 5/5 C-sim PASS, co-sim PASS.
- **`attention_accel`** — fused QKV dot-product + softmax (exp LUT) + output
  accumulation. `N_HEADS=3`, `HEAD_DIM=64`. 84 BRAM (29%) / 563 DSP (45%).
  4/4 C-sim PASS, co-sim PASS.

## Vivado integration (`vivado/`)

Each subfolder holds the Tcl script that builds the block design, adds the
HLS-exported IP (from `export_ip`/`export_both` above), and runs
synthesis → implementation → bitstream:

```
cd vivado\vit_accel_int4_v2
vivado -mode batch -source build_design_int4_v2.tcl
```

The script expects the HLS-exported IP at
`../vit_gemm/vit_gemm_accel_int4/kv260_solution/impl/ip` relative to the
Vivado project directory (the original project layout, where the HLS run
lived in a sibling `vit_gemm/` folder) — since this repo reorganizes the HLS
kernel into `hls_kernels/gemm_accel_int4/`, update the `ip_repo_gemm_int4`
path near the top of the Tcl script to point at wherever you ran
`export_ip`/`export_both` for that kernel. `SKIP_BD_REBUILD=1 vivado -mode
batch -source build_design_int4_v2.tcl` re-runs only synth/impl.

- **`vit_accel_int4_v2`** — **final, deployed** design. Single-kernel INT4
  GEMM only, 220 MHz. Timing closes (WNS +0.062 ns, WHS +0.010 ns). This is
  the build whose bitstream is in `deploy/design_1_wrapper.bit`.
- **`vit_accel_int4`** — first INT4-only attempt @ 250 MHz. **Failed timing
  closure** (WNS −0.017 ns default, −0.090 ns with `PhysOpt` exploration).
  Kept for reference only.
- **`vit_accel`** — earlier 3-kernel INT8 design (`gemm_accel` +
  `layernorm_accel` + `attention_accel`) @ 250 MHz. Synthesized/implemented
  successfully (WNS +0.006 ns) but never flashed as the final system —
  superseded by the single-kernel INT4 deployment.

## Deployment (`deploy/`)

- **`design_1_wrapper.bit`** + **`design_1_wrapper.hwh`** — the final
  bitstream and hardware handoff file actually flashed to the physical
  KV260 board (converted to `.bin` via `bootgen` before flashing).
- **`vit_inference.py`** — PYNQ driver. Loads the bitstream as an overlay,
  loads INT4-quantized weights (see `quantization/`), and runs the full
  ViT-Tiny classification pipeline: GEMM stages dispatch to the FPGA
  accelerator, everything else (LayerNorm, attention, softmax, residuals)
  runs on the ARM PS in Python/NumPy. Also supports `--accuracy_dir` for
  top-1/top-5 accuracy measurement on a labeled image set.
- **`power_monitor.py`** — samples on-board power via the INA260 sensor at
  20 Hz during inference, separating idle from active-execution power.
- **`build_labels.py`**, **`run_onnx_inference.py`**, **`debug_apctrl.py`**,
  **`debug_gemm_timing.py`**, **`debug_logits.py`**, **`debug_scaleout.py`**
  — supporting utilities used during bring-up and debugging of the deployed
  pipeline (AXI-Lite control register inspection, GEMM call timing, ONNX
  cross-check, requantization/scale debugging).

## Quantization (`quantization/`)

- **`export_int4_weights.py`** — exports trained ViT-Tiny weights
  (`facebook/deit-tiny-patch16-224`) from PyTorch into the INT4 format
  consumed by `gemm_accel_int4`: computes per-tensor INT4 quantization
  scales, fuses Q/K/V projections where applicable, and writes separate
  FP32 files for LayerNorm/classifier/patch-embedding (which stay on the PS).
- **`calibrate_vit.py`** / **`calibrate_ranges_quick.py`** — activation range
  calibration passes used to derive `deit_tiny_ranges.json`.
- **`deit_tiny_ranges.json`** — calibrated per-layer activation ranges used
  by the quantization flow.

## Profiling (`profiling/`)

- **`profile_vit_singlecore.py`** / **`benchmark_cpu_gpu_power.py`** — the
  `torch.profiler`-based CPU (AMD Ryzen, FP32) and GPU (GTX 1650 Ti, FP32)
  baseline profiling that identified linear layers (42.4%) and LayerNorm
  (37.3%) as the dominant CPU hotspots, motivating the choice of GEMM,
  LayerNorm, and attention as FPGA acceleration targets.

## Key measured results

- **GEMM kernel speedup (measured, real KV260 hardware): 245.8×** — 78.5 ms
  on the FPGA vs 19,290.5 ms for the same algorithm run as a software
  emulation. GEMM-kernel-only comparison, not an end-to-end comparison
  against the CPU baseline.
- **On-board power**: P_idle ≈ 5.0 W, P_active ≈ 5.8 W, P_accel (FPGA-only
  delta) ≈ +0.8 W.
- End-to-end INT4 classification accuracy has not been rigorously validated
  on a full labeled set; the dominant identified error source is the single
  scalar INT4 quantization scale per GEMM call (an architectural limitation
  of per-tensor 4-bit quantization, not a software bug).

See the thesis for full methodology, resource/timing tables, and discussion.
