# Dec29 Update — Optimized Self-Contained Engines

Pre-patched, self-contained source snapshots of both Dec 29 optimized Strata engines ready to build out of the box (no upstream checkout or manual patching required):

- **`nemochonk/`**: Latest `sm_60`-optimized `strata-nemochonk` engine (`Mistral 5 NemoChonk Nano 95B UD-Q8_K_XL` / `UD-Q4_K_XL`) + `terminal/serve/` Python server.
- **`qwen4/`**: Latest `sm_60`-optimized `strata` (`q4_lite`) engine (`Qwen4-35B-A3B QUASAR-QAT Q6_K` / `UD-Q4_K_XL` / `UD-Q6_K_XL` / `Q8_0`) + `terminal/serve/` Python server.

## Quick Build

Use the helper script from the sibling folder:

```bash
# 1x P100 or 2+ P100s (sm_60)
bash "../Kernel optimizations/scripts/build-engines.sh" --target p100

# Mixed P100 (sm_60) + V100 (sm_70) fatbinary
bash "../Kernel optimizations/scripts/build-engines.sh" --target p100+v100
```

See [`../README.md`](../README.md) for full benchmarks, kernel details, multi-GPU parallel configurations, and plug-and-play upgrade instructions.
