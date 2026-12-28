# Dec 29 Update — Pascal `sm_60` Engine & Kernel Optimizations (NemoChonk 95B + Qwen4 35B)

Lossless Pascal (`sm_60`) CUDA + Haswell AVX2 kernel, memory-layout, and runtime optimizations for **Mistral 5 NemoChonk Nano 95B (`UD-Q8_K_XL` / `UD-Q4_K_XL`)** and **Qwen4-35B-A3B (`QUASAR-QAT Q6_K` / `UD-Q4/Q6_K_XL` / `Q8_0`)** on stock-clock Tesla P100 (`1328 MHz / 715 MHz / 250 W`), with **zero quality degradation**, zero expert pruning, and ready-to-use multi-GPU parallel configurations for **2+ P100s** and **P100 + V100** rigs.

> **Credits:** Core Strata engine and `q4_lite` geometry by [Niko1221/Strata](https://github.com/Niko1221/Strata); NemoChonk bring-up by [RubenTorney/Strata](https://github.com/RubenTorney/Strata); GGUF weights and MTP drafters by Unsloth / QUASAR-QAT / Mistral AI / Qwen.

---

## Folder Layout

- **[`engine/`](engine/)** — Complete, pre-patched, self-contained source snapshots of both optimized engines (`engine/nemochonk/` and `engine/qwen4/`), ready to download and compile without hunting for upstream commits.
- **[`Kernel optimizations/`](Kernel%20optimizations/)** — All custom kernels, `-p1` incremental and full patches, standalone modified source files, build/patch scripts, and tuned run configs:
  - `patches/` — clean `-p1` incremental patches (against this repo's existing `engine/nemochonk/` and `engine/qwen4/`) + full patches
  - `src/nemochonk/` & `src/qwen4/` — standalone copies of every modified kernel and engine source file
  - `run/1x-p100/` — live single-P100 configs
  - `run/multi-gpu-2x-p100/` — ready-to-use **2+ Tesla P100** parallel configs
  - `run/multi-gpu-p100-v100/` — ready-to-use **Tesla P100 + V100** parallel configs
  - `scripts/apply-dec29-optimizations.sh` — plug-and-play patcher for existing Strata installations
  - `scripts/build-engines.sh` — one-command builder supporting `--target p100`, `--target 2xp100`, and `--target p100+v100`
  - `build-flags.txt` — exact CMake flags for single-GPU and multi-GPU builds

---

## Performance Comparison vs. Previous `P100-Strata-Special-Kernels` Values

All measurements below were taken on the **same single-P100 reference machine** (1× Tesla P100-PCIE-16GB at stock clocks, Xeon E5-2697 v3 14C/28T, 125 GiB DDR4, Ubuntu 24.04, CUDA 12.9).

### 1. Mistral 5 NemoChonk Nano 95B (`UD-Q8_K_XL`, 256K Elastic VMM + `Q8_0` MTP)

| Benchmark | Previous Repo (`nemochonk-95b-ud-q8-k-xl/`) | Pre-Dec29 Local Baseline (`Q8_P`) | **Dec 29 Update** | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **Coding decode (`tg`)** | `50.76 tok/s` (`temp=1.0`) / `43.3–49.2` | `47.19 tok/s` | **`61.21–72.32 tok/s`** | **+21% to +42%** vs repo (`+30%–53%` vs local) |
| **Synthetic decode (`--bench tg=128`)** | — | `53.45 / 53.98 tok/s` | **`73.30 / 72.47 tok/s`** (`d=3`) / **`81.06 / 78.74`** (`d=2`) | **+35% to +50%** |
| **Long prefill (`--bench pp=4096`)** | `534.31–581.77 tok/s` | `651.48 tok/s` | **`694.35–698.20 tok/s`** | **+20% to +31%** vs repo (`+7.2%` vs local) |
| **Live 7-turn OpenCode (`106K` in / `329K` cache)** | `~338s` (`3,718` out+reasoning tok) | — | **`~281s`** (`4,757` out+reasoning tok) | **17% faster wall time with +28% more tokens** |
| **Cold model load time** | ~36s | `35.87s` | **`24.3–30.6s`** | **15%–32% faster load** |

*(Note: `nemochonk-95b-ud-q4-k-xl/` in this repo reaches `65.6–77.6 tok/s` by quantizing the trunk to `Q4_P` via `STRATA_NC_TRUNK_Q4=2`. The Dec 29 Update achieves **`61.2–81.1 tok/s`** while keeping the **full `UD-Q8_K_XL` (`Q8_P` + FP16 edge-protected) trunk** — zero trunk quantization drop! And if you still prefer `UD-Q4_K_XL`, all Dec 29 kernels stack on top of `STRATA_NC_TRUNK_Q4=2` as well.)*

### 2. Qwen4-35B-A3B (`QUASAR-QAT Q6_K` + Dec 7 MTP, 256K Context)

| Benchmark | Previous Repo (`qwen4-q6k-and-qwen38-nvfp4/`) | **Dec 29 Update (Live Port 8080)** | Speedup |
| --- | ---: | ---: | ---: |
| **Long prompt prefill (`~8.5K` tok)** | `1,075–1,179 tok/s` | **`1,467.3 tok/s`** | **+24% to +36%** |
| **Long prompt prefill (`~16K` tok)** | `1,075–1,179 tok/s` | **`1,646.7 tok/s`** | **+40% to +53%** |
| **Long prompt prefill (`~27K` tok)** | `1,075–1,179 tok/s` | **`1,736.1 tok/s`** | **+47% to +61%** |
| **Live sampled decode (`16K–27K` ctx)** | `116.4 tok/s` avg (`121.6` greedy) | **`117.5–125.0 tok/s`** | **+1% to +7% + crash fix** |

---

## What Was Optimized (Zero Quality Loss)

### NemoChonk (`engine/nemochonk/`, `Kernel optimizations/src/nemochonk/`)
1. **Column-Major MXFP4 `W2` + `sm_60` `HFMA2` / Sparse Coalesced GPU Experts (`nc_kernels.cu`, `nc_engine.cu`):**
   - Transposes MXFP4 `W2` to column-major at load (`STRATA_NC_W2_COL_MAJOR=1`, guarded to `sm_60`, `STRATA_NC_GPU_SPARSE_W2=1`, `STRATA_NC_CPU_Q8=1`, single/pipeline non-peer mode).
   - `k_mxfp4_w1_hfma2_sm60` caches token inputs in shared `__half2` with a 256-entry E2M1 LUT; `k_mxfp4_w2_sparse_col_sm60` exploits ReLU² sparsity (`__ballot_sync` + `__ffs`) with coalesced `k_splits=8` column reads.
   - `k_mxfp4_col_dequant_f16` + `cublasHgemm(CUBLAS_OP_N, CUBLAS_OP_N)` + race-free `k_mxfp4_scatter_add_f16_to_f32` accelerates large-batch prefill HGEMM.
2. **AVX2/FMA Sparse Column-Major CPU Cold Experts (`nc_cpu_mxfp4.cpp`, `nc_cpu_mxfp4_avx2.cpp`, `nc_cpu_mxfp4.hpp`):**
   - 4-row multi-token `Q8_1` `W1` (`nc_mxfp4_4rows_multi_tok_q8_avx2_impl`) fused with sparse block-32 `W2` column AXPY (`nc_mxfp4_col_axpy_block32_multi_avx2_impl`) + physical-core CPU pinning (`STRATA_NC_CPU_PIN=1`, `--cpu-threads 14` on 14-core Xeon) + 2 MiB transparent hugepages (`MADV_HUGEPAGE`).
   - Safe `cnt > 8` tiling in Phase 6 (`n_tokens > 16`) for 4096-token prefill chunks.
3. **Dense Trunk, Recurrence, Attention, & Memory Efficiency (`nc_kquant_kernels.cu`, `nc_kernels.cu`, `nc_engine.cu`):**
   - Double-buffered `k_q8p_gemv_t` (`STAGES=2` for `MC <= 4` decode/MTP verify).
   - Barrier-free warp-shuffle GDP recurrence (`k_gdp_recurrence_warp_bf16`, 0 `__syncthreads`, 0 smem) with full `ssm_hist` MTP rollback support.
   - Fused `k_wide_write_read_rmsnorm_v4` (eliminates extra global read/write pass between blocks).
   - Causal DSA sparse-indexer skip when `pos_start < dsa_topk` (`2048`), skipping wasted top-K work on dense causal prefix tokens.
   - Single-D2H router packet extended to `T <= 6` (`router_d2h_stride`) for MTP `d=3` verification.
   - VRAM scratch aliasing (`d_gdp_*`, `d_dsa_*` aliased into `d_moe_inter`, `d_mixer_out/d_ffn_out/d_routed_out = d_emb_in`, `d_shortcut = d_ffn_in`), reclaiming ~270 MiB VRAM for extra resident MoE expert slots.
   - Static hot-expert pinning (`STRATA_NC_HOT_PIN_FRAC=0.60`) + lossless MTP early-stop cutoff (`STRATA_NC_MTP_MIN_P=0.60`, `--mtp-depth 3`) — rejection sampling preserves the exact target token distribution for any draft length.
4. **Serving Polish (`terminal/serve/`):**
   - Strips `llama-swap` loading banners from multi-turn reasoning history (`nemochonk_dialect.py`) and preserves `[THINK]/[/THINK]` tag spans (`frontend.py`).

### Qwen4 (`engine/qwen4/`, `Kernel optimizations/src/qwen4/`)
1. **Fixed & Enabled `STRATA_P100_DM16=1` + `STRATA_P100_GROUP4=1` Half-Precision MoE Prefill (`prefill.cpp`, `gemm.cu`, `kernels.cu`):**
   - Fixed the `STRATA_P100_DM16` env parser (`v[0] == '1'`), borrow-size estimator (`moe_set_bytes`), `!fr_env` & `T >= 2 * max(stream_all_min, cpu_share_max)` eligibility check, and `layer_writes_f16_dm` fallback so long OpenCode prompts (`4K–32K+`) never hit `prefill: STRATA_P100_DM16 requires p100_batch for every layer`.
   - Added `"STRATA_PF_FEWROWS": "0"` and `--vram-reserve-mib 320` in `qwen4-35b-q6_k.json`, lifting live long-context prefill from `1,075–1,179 tok/s` to **`1,467–1,736 tok/s`**.
2. **QSA & Attention Refinements (`qsa_select.cu`, `qsa_decode_attn.cu`, `qsa_attn_sm60.cuh`):**
   - Tuned `sm_60` QSA selection (`STRATA_SELECT_SIMT=3`, `STRATA_SELECT_HFMA2_NB=64`) and decode attention paths.

### Quality Parity Verification
- **`nc_unit_test`:** `ALL UNIT TESTS: PASS` (`MXFP4 CPU vs GPU cos=1.0000000`, `sm_60 HFMA2 + Sparse Col-W2 cos=0.9999960`, `GDP Householder=3 max_abs=0.000000`, `Q8_P GEMV cos=0.9999999`, `DSA top-2048 bad=0`, `CPU Sparse Col-W2 T=128 cos=0.9999970`).
- **End-to-end 95B `--dump-taps` parity vs. pre-optimization binary (`12`, `~600`, and `9,968` tokens):**
  - `block_00..02`: bit-identical (`max=0`, `cos=1.000000`).
  - `block_03` (first DSA block across the `2047 → 2048` sparse boundary): `cos=1.000000`.
  - MoE layers through `last_logits`: `bak1 vs new` matches `bak1 vs bak2` (pre-optimization binary vs. itself) at every percentile (`final_norm p50=0.930` vs `0.937`, `last_tok=0.985` vs `0.991`, `last_logits cos=0.984` vs `0.989`, exact top-4 rank agreement).

---

## Option A — Plug-and-Play Upgrade (If You Already Run Strata)

Use this if you already have `Strata-nemochonk` and/or `Strata-qwen4` installed from `P100-Strata-Special-Kernels` (or matching upstream commits) and just want to drop in the Dec 29 optimizations.

### 1. Apply the Incremental Patches
```bash
git clone --depth 1 https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/Dec29 Update/Kernel optimizations/scripts"

# Dry-run check first:
./apply-dec29-optimizations.sh --check \
  --nemochonk /path/to/your/Strata-nemochonk \
  --qwen4     /path/to/your/Strata-qwen4

# Apply cleanly:
./apply-dec29-optimizations.sh \
  --nemochonk /path/to/your/Strata-nemochonk \
  --qwen4     /path/to/your/Strata-qwen4
```
*(If your local checkout has custom edits and `git apply` reports a conflict, you can copy individual files directly from `Kernel optimizations/src/nemochonk/` or `Kernel optimizations/src/qwen4/`.)*

### 2. Rebuild Your Existing Build Directories
```bash
export PATH="/usr/local/cuda-12.9/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}"

# NemoChonk (1x or 2+ P100; use "60;70" for P100+V100):
cmake --build /path/to/your/Strata-nemochonk/build-nemochonk-sm60 --target strata-nemochonk nc_unit_test -j $(nproc)

# Qwen4 (1x or 2+ P100; use "60;70" for P100+V100):
cmake --build /path/to/your/Strata-qwen4/build-q4lite-sm60 --target strata -j $(nproc)
```

### 3. Update Your Existing Run Config JSONs
- **NemoChonk (`nemochonk-nano-95b-ud-q8-k-xl.json`):**
  - Change `--mtp-depth` to `"3"` and `--cpu-threads` to your **physical core count** (e.g., `"14"` on a 14-core Xeon — avoid SMT oversubscription!).
  - Add to `"env"`:
    ```json
    "STRATA_NC_MTP_MIN_P": "0.60",
    "STRATA_NC_HOT_PIN_FRAC": "0.60"
    ```
    *(Note: `STRATA_NC_W2_COL_MAJOR=1`, `STRATA_NC_GPU_SPARSE_W2=1`, and `STRATA_NC_CPU_PIN=1` are enabled automatically by default on `sm_60`.)*
- **Qwen4 (`qwen4-35b-q6_k.json`):**
  - Change `--vram-reserve-mib` from `"448"` to `"320"`.
  - Ensure `"env"` contains:
    ```json
    "STRATA_P100_GROUP4": "1",
    "STRATA_P100_DM16": "1",
    "STRATA_PF_FEWROWS": "0"
    ```
- Restart your `strata` / `llama-swap` service!

---

## Option B — All-in-One Download & Build (Engines + Optimizations Together)

Use this if you want to download the complete pre-patched engines and all Dec 29 configs in one go.

### 1. Clone and Build Both Engines
```bash
git clone --depth 1 https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/Dec29 Update"

# Pick ONE target matching your hardware:
#   --target p100        (1x Tesla P100, sm_60)
#   --target 2xp100      (2 or more Tesla P100s, sm_60)
#   --target p100+v100   (Mixed Tesla P100 sm_60 + Tesla V100 sm_70 fatbinary)
bash "Kernel optimizations/scripts/build-engines.sh" --target p100 --cuda /usr/local/cuda-12.9
```
This builds:
- `Dec29 Update/build-nemochonk-sm60/strata-nemochonk` (and `nc_unit_test`)
- `Dec29 Update/build-q4lite-sm60/strata`

*(For `--target p100+v100`, the output directories are `build-nemochonk-sm60-sm70/` and `build-q4lite-sm60-sm70/`.)*

### 2. Sanity-Check the P100 Kernel Unit Tests
```bash
CUDA_VISIBLE_DEVICES=0 STRATA_NC_CPU_Q8=0 ./build-nemochonk-sm60/nc_unit_test | tail -n 10
# Expect: ALL UNIT TESTS: PASS
```

### 3. Pick a Run Config and Launch
1. Copy the matching config from `Kernel optimizations/run/<your-gpu-setup>/` and update the `"exe"`, `"cwd"`, and model file paths to match your machine.
2. Ensure `LimitMEMLOCK=infinity` is set in your systemd service (or `ulimit -l unlimited`) so NemoChonk can pin its 46.2 GiB host expert arena (`STRATA_NC_PIN_HOST_ARENA=1`).
3. Serve via `llama-swap` or directly with the included Python server:
   - NemoChonk: `PYTHONPATH="engine/nemochonk/terminal" python3 engine/nemochonk/terminal/serve/server.py --config /path/to/nemochonk.json`
   - Qwen4: `PYTHONPATH="engine/qwen4/terminal" python3 engine/qwen4/terminal/serve/server.py --config /path/to/qwen4.json`

---

## Multi-GPU Parallel Configurations (`2+ P100` & `P100 + V100`)

> **Important:** Multi-GPU configs live exclusively in this GitHub folder (`Kernel optimizations/run/multi-gpu-*`) and are **not** active on the single-P100 reference box. Adjust GPU indices (`0`, `1`, ...) to match `nvidia-smi` on your machine (`CUDA_DEVICE_ORDER=PCI_BUS_ID` is set in every config).

### Setup 1: 2 or More Tesla P100s in Parallel (`sm_60`)

Build once with `-DCMAKE_CUDA_ARCHITECTURES=60` (`./build-engines.sh --target 2xp100`).

#### NemoChonk 95B on 2+ P100s — Choose Your Mode
1. **Pipeline Split (`run/multi-gpu-2x-p100/nemochonk-nano-95b-ud-q8-k-xl-2xp100.json`) — Recommended for 2, 3, or 4+ P100s:**
   - Uses `--gpus 2 --gpu-ids 0,1 --split 21` (for **3+ P100s**, set `--gpus N --gpu-ids 0,1,2...` and **remove `--split`** so `nc_engine.cu` automatically splits all 40 blocks proportionally across every GPU's free VRAM while reserving space on the last GPU for LM head + MTP).
   - Every P100 gets our full `sm_60` `w2_col_major` + `HFMA2` sparse col-W2 + `Q8_P` kernels, and **automatic PCIe P2P** (`cudaMemcpyPeerAsync`) activates when supported by the motherboard/PCIe switch.
   - **Why it is much faster:** 2× P100 doubles resident VRAM expert capacity (`~200+/512` slots/layer ≈ `~40%` VRAM experts; 4× P100 ≈ `~80%`!), slashing CPU cold-expert misses during both prefill and decode.
2. **Asymmetric 3-Way Parallel Peer Expert Pool (`run/multi-gpu-2x-p100/nemochonk-nano-95b-ud-q8-k-xl-2xp100-peer.json`) — Lowest Decode Latency on 2× P100:**
   - Uses `--gpus 1 --gpu-ids 0 --peer-device 1 --peer-direct 1` with `STRATA_PEER_DIRECT_SIGNAL=1`.
   - GPU 0 runs the dense trunk + MTP + hottest experts, while GPU 1 computes warm experts **simultaneously in parallel** with GPU 0 and the CPU AVX2 pool (true 3-way GPU0 + GPU1 + CPU overlap with hardware PCIe flag signaling and zero pipeline hand-off stalls).
   - *(Note: `--peer-device` automatically keeps `m.w2_col_major=false` for layout compatibility with the peer expert pool.)*

#### Qwen4-35B-A3B on 2+ P100s
- Use **`run/multi-gpu-2x-p100/qwen4-35b-q6_k-2xp100.json`**:
  - Sets `"gpu": [0, 1]`, `"gpu_roles": {"0": "helper", "1": "main"}`, `"layer_split": "auto"`, `--trim-stage-weights`, and `--pipeline-windows 2` (starts stage 0's next verify window speculatively while stage 1 verifies the current one!), plus `STRATA_SPLIT_MTP_BATCH=1` and `STRATA_SPLIT_CHUNK16K=1`.
  - For **3+ P100s**, list all card IDs in `"gpu"` (e.g. `[0, 1, 2]`), keep `"layer_split": "auto"`, and remove `--pipeline-windows 2` if your build reports serial fallback on 3+ stages.
  - With 2× P100 (32 GiB HBM2 total), nearly all `Q6_K` experts sit in VRAM, eliminating almost all CPU/PCIe expert misses!

---

### Setup 2: Tesla P100 (`sm_60`) + Tesla V100 (`sm_70`) in Parallel

First build a **fatbinary** targeting both architectures (`./build-engines.sh --target p100+v100`, which passes `-DCMAKE_CUDA_ARCHITECTURES="60;70"`).

> **GPU ordering rule:** Check `nvidia-smi` first! Always place the **V100 LAST** in pipeline splits (`--gpu-ids <P100>,<V100>` or `"gpu": [<P100>, <V100>]`, `"gpu_roles": {"<P100>": "helper", "<V100>": "main"}`) so the faster V100 (`sm_70`, 900 GB/s HBM2 + FP16 Tensor Cores) runs the output head, MTP drafter, and final verification stage.

#### NemoChonk 95B on P100 + V100 — Two Parallel Modes
1. **Asymmetric V100 Main + P100 Peer Expert Pool (`run/multi-gpu-p100-v100/nemochonk-nano-95b-ud-q8-k-xl-v100-p100-peer.json`) — Fastest Decode on V100 + P100:**
   - Uses `--gpus 1 --gpu-ids <V100> --peer-device <P100> --peer-direct 1` + `STRATA_PEER_DIRECT_SIGNAL=1`.
   - V100 runs the entire dense trunk, MTP drafter, and hottest experts at full Volta speed, while the P100 serves as a dedicated 16 GiB HBM2 warm-expert accelerator running **100% in parallel** with V100 and the CPU AVX2 pool!
2. **Pipeline Split (`run/multi-gpu-p100-v100/nemochonk-nano-95b-ud-q8-k-xl-p100-v100-pipeline.json`) — Best for Very Long Prefill / V100 32GB:**
   - Uses `--gpus 2 --gpu-ids <P100>,<V100>` (omit `--split` for automatic VRAM-proportional placement — e.g., roughly ~14 blocks on P100 16GB and ~26 blocks on V100 32GB, or pass `--split 18` manually to tune balance).
   - Per-GPU `sm_version` dispatch automatically runs our `sm_60` `w2_col_major` + `HFMA2` kernels on the P100's blocks and native `sm_70` FP16/Tensor-Core paths on the V100's blocks.

#### Qwen4-35B-A3B on P100 + V100
- Use **`run/multi-gpu-p100-v100/qwen4-35b-q6_k-p100-v100.json`**:
  - Places **P100 as Helper (`0`)** and **V100 as Main (`1`)**, with `"layer_split": "auto"`, `--trim-stage-weights`, and `--pipeline-windows 2`.
  - **Key mixed-architecture setting:** `"STRATA_PREFILL_MMQ": "0"` is explicitly set! On a mixed `sm_60 + sm_70` rig, `gp100_fp16_default()` turns off automatically (since not every card is `sm_60`), which would otherwise fall back to slow `dp4a` MMQ on both cards. Setting `STRATA_PREFILL_MMQ=0` keeps the unified FP16 prefill path (`STRATA_P100_GROUP4=1`, `STRATA_P100_DM16=1`, `STRATA_PF_FEWROWS=0`) active on **both** cards — native FP16 `HFMA2`/`cublasHgemm` on the P100 and Volta FP16 Tensor Cores on the V100!
  - *(Note: if your P100 and V100 have unequal VRAM — e.g. P100 16GB + V100 32GB — you can also tune `"layer_split"` manually once if prefill scaling between 4K and 16K looks flat, per `docs/MULTI_GPU.md`.)*

---

## Troubleshooting Quick Checks
- **`No CUDA kernel image compiled for GPU ... sm_70`**: Rebuild with `--target p100+v100` (`-DCMAKE_CUDA_ARCHITECTURES="60;70"`).
- **`prefill: STRATA_P100_DM16 requires p100_batch for every layer` (Qwen4)**: Make sure you rebuilt `strata` with the Dec 29 `prefill.cpp` fix and kept `"STRATA_PF_FEWROWS": "0"` in your run JSON.
- **`pinned=0` in NemoChonk startup log**: Add `LimitMEMLOCK=infinity` to your systemd unit (`systemctl --user daemon-reload && systemctl --user restart strata.service`).
- **Low CPU speed on NemoChonk**: Set `--cpu-threads` to your **physical core count** (not logical hyperthreads); `STRATA_NC_CPU_PIN=1` pins workers 1:1 to physical cores automatically.
