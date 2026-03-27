# Testing the MoE Expert Cache Prototype

## Build

```bash
cd ~/dev/llama.cpp

cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)
```

## Download models

Small MoE model for quick iteration:

```bash
huggingface-cli download allenai/OLMoE-1B-7B-0924-Instruct-GGUF \
  olmoe-1b-7b-0924-instruct-q4_k_m.gguf --local-dir models/
```

Mistral Small 4 (the actual target — 24B active / 119B total, 128 experts):

```bash
huggingface-cli download bartowski/Mistral-Small-4-Instruct-2506-GGUF \
  Mistral-Small-4-Instruct-2506-Q4_K_M.gguf --local-dir models/
```

## Run benchmarks

### 1. Baseline: static CPU offload

```bash
./build/bin/llama-bench \
  -m models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf \
  -ngl 99 -ot "exps=CPU" \
  -p 512 -n 128 -r 3
```

### 2. Expert cache (UMA + LRU prefetch)

```bash
./build/bin/llama-bench \
  -m models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf \
  -ngl 99 --expert-cache \
  -p 512 -n 128 -r 3
```

### 3. Correctness check

```bash
# baseline output
./build/bin/llama-cli \
  -m models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf \
  -ngl 99 -ot "exps=CPU" \
  -p "Explain the Pythagorean theorem." -n 100 --seed 42 \
  2>/dev/null | tail -1 > /tmp/baseline.txt

# expert cache output
./build/bin/llama-cli \
  -m models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf \
  -ngl 99 --expert-cache \
  -p "Explain the Pythagorean theorem." -n 100 --seed 42 \
  2>/dev/null | tail -1 > /tmp/expert_cache.txt

# compare (may differ slightly due to GPU vs CPU float reduction order)
diff /tmp/baseline.txt /tmp/expert_cache.txt
```

### 4. Quick smoke test with OLMoE

If Mistral Small 4 is too slow to iterate on:

```bash
./build/bin/llama-bench \
  -m models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  -ngl 99 -ot "exps=CPU" -p 512 -n 128

./build/bin/llama-bench \
  -m models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  -ngl 99 --expert-cache -p 512 -n 128
```

## What to look for

- Expert cache stats print at context destruction (stderr), look for:
  `expert_cache: hit_rate=XX.X% hits=N misses=N prefetches=N`
- Hit rate should climb above 80% after warmup
- Token generation (tg) speed should be faster than `--cpu-moe` baseline
- First token will be slow (cold LRU, 100% misses) — that's expected
- Prompt processing (pp) may be slower due to eval callback sync overhead

## If something breaks

- **Crash on load**: the managed buffer might not be supported on your GPU.
  Needs compute capability >= 6.0 (Pascal+). Check with `nvidia-smi`.
- **Slower than baseline**: the eval callback adds per-layer sync points.
  Try generating more tokens (-n 500) to amortize warmup cost.
- **Output diverges**: expected — CPU vs GPU float reductions differ.
  Check that the output is coherent, not that it's bit-identical.
