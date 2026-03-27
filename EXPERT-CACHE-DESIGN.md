# MoE Expert Cache via CUDA Unified Memory

## 1. Context

Large Mixture-of-Experts models like Mistral Small 4 (119B total, 24B active) don't fit in consumer GPU VRAM. The current solution (`--cpu-moe` / `-ot exps=CPU`) keeps all expert weights in CPU RAM and computes expert matmuls on the CPU. This works but is slow — every token pays full PCIe round-trip latency for every active expert.

The observation: MoE expert activation patterns have strong temporal locality. Across consecutive tokens, the same small subset of experts tends to be reused. If we can keep recently-active experts in GPU memory and predict which ones will be needed next, we can avoid most of the CPU round-trips.

**Goal**: Run Mistral Small 4 Q4_K_M at usable speeds on a single RTX 3090 (24 GB VRAM + system RAM), faster than static CPU offloading.

---

## 2. Architectural Overview

```
CURRENT FLOW (--cpu-moe):

  Expert tensors in CPU RAM --> CPU computes expert matmuls --> results to GPU via PCIe
  Every token, every expert hits PCIe. No caching.


NEW FLOW (--expert-cache):

  Expert tensors in CUDA Unified Memory (physically in CPU RAM)
       |
       |  cudaMemPrefetchAsync() for LRU-predicted experts
       v
  Hot experts auto-migrated to GPU VRAM by CUDA driver
       |
       v
  GPU computes expert matmuls at full speed (cache hits)
  Page faults handle cold experts (cache misses, ideally rare)
```

The system has three layers:

1. **CUDA Unified Memory allocation** — Expert weight tensors are allocated with `cudaMallocManaged()` instead of `cudaMalloc()` or CPU malloc. This creates a single address space accessible from both CPU and GPU. The CUDA driver manages page migration at 2 MB granularity.

2. **LRU tracking** — Per-layer least-recently-used lists track which experts were activated. Updated in real-time during graph execution via the ggml eval callback, which observes `ffn_moe_topk` tensors as they're computed.

3. **Prefetch hinting** — Before each forward pass, `cudaMemPrefetchAsync()` is called for the top LRU experts (2x the active expert count per layer). This tells the CUDA driver to migrate those pages to GPU before they're needed, overlapping transfer with other work.

---

## 3. Other Considered Solutions

### Explicit GPU buffer pool
Allocate a fixed GPU-side buffer, copy expert weights in/out with `cudaMemcpyAsync`. Gives full control over what's in VRAM and byte-precise transfers (no 2 MB page granularity waste). Higher performance ceiling but significantly more code — need manual buffer management, fragmentation handling, and double-buffering for overlap.

**Why not chosen**: Too complex for a prototype. UMA gets 80% of the benefit with 20% of the code.

### Environment variable approach (`GGML_CUDA_ENABLE_UNIFIED_MEMORY`)
llama.cpp already has a code path that allocates ALL CUDA memory via `cudaMallocManaged` when this env var is set. This puts everything in unified memory, not just experts.

**Why not chosen**: Too coarse. Putting KV cache and compute buffers in managed memory adds page fault overhead to operations that should always be on GPU. The expert-only approach is surgical.

### Gating pre-evaluation
Evaluate the gating network (a small linear projection) on CPU before the GPU graph runs, to predict which experts will be activated. Use those predictions for prefetching.

**Why not chosen for Phase 2**: The gating prediction is only accurate for the first MoE layer (it uses the current hidden state). For deeper layers, the hidden state changes after each layer, making predictions inaccurate. LRU-based temporal locality prediction is simpler and works across all layers. Gating pre-evaluation remains a possible Phase 3 enhancement.

### SSD/NVMe tiering
Use mmap to extend beyond RAM into SSD for truly massive models. Expert weights would live on disk and be paged into RAM/VRAM on demand.

**Why not chosen**: Out of scope for this prototype. Could be layered on top later.

---

## 4. Technical Description

### 4.1 Files changed

```
MODIFIED (137 lines across 8 files):
  ggml/src/ggml-cuda/ggml-cuda.cu   +71  managed buffer type, prefetch function, proc_address
  common/arg.cpp                     +28  --expert-cache flag, buffer type resolution
  src/llama-context.cpp              +28  cache init, prefetch call, eval callback setup, stats
  src/llama-context.h                 +6  moe_cache member, forward declaration
  include/llama.h                     +1  expert_cache field in llama_context_params
  common/common.h                     +1  expert_cache field in common_params
  common/common.cpp                   +1  param forwarding
  src/CMakeLists.txt                  +1  new source file

NEW (265 lines across 2 files):
  src/llama-moe-cache.h              70 lines
  src/llama-moe-cache.cpp           195 lines
```

### 4.2 Managed memory buffer type (`ggml-cuda.cu`)

A new CUDA buffer type that allocates via `cudaMallocManaged()`:

- **Allocation**: `cudaMallocManaged()` followed by `cudaMemAdvise(SetPreferredLocation, cudaCpuDeviceId)` (pages default to CPU RAM) and `cudaMemAdvise(SetAccessedBy, device)` (GPU creates page table mappings).
- **Interface reuse**: Uses the standard CUDA buffer interface (`ggml_backend_cuda_buffer_interface`) for all operations — `cudaFree`, `cudaMemcpy`, and `cudaMemset` all work transparently on managed memory.
- **Scheduler compatibility**: Reuses `ggml_backend_cuda_buffer_type_get_name` as the `get_name` function pointer, so `ggml_backend_buft_is_cuda()` returns true. This ensures the scheduler routes expert operations to the GPU backend.
- **Discovery**: Exposed via `ggml_backend_reg_get_proc_address(reg, "ggml_backend_managed_buffer_type")`, keeping the common/ layer backend-agnostic — no CUDA headers needed outside of ggml-cuda.

A prefetch helper `ggml_backend_cuda_prefetch_range(ptr, size, device)` wraps `cudaMemPrefetchAsync` and is similarly exposed via proc_address.

### 4.3 CLI flag resolution (`arg.cpp`)

The `--expert-cache` flag sets `params.expert_cache = true`. During argument validation (before the null-terminator is appended to `tensor_buft_overrides`), the managed buffer type is discovered by iterating backend registries:

```
for each backend registry:
    look up proc_address("ggml_backend_managed_buffer_type")
    if found: call it with main_gpu device, push override with LLM_FFN_EXPS_REGEX
```

The regex `\.ffn_(up|down|gate|gate_up)_(ch|)exps` matches all MoE expert weight tensors across all supported architectures (Mixtral, OLMoE, DeepSeek-V3, Qwen-MoE, etc.).

### 4.4 LRU cache (`llama-moe-cache.h/cpp`)

**State**: Per-layer `std::list<int>` (front = most recent) + `std::unordered_map<int, iterator>` for O(1) lookup/update.

**Prefetch** (`prefetch()`): Before each `graph_compute`, iterates LRU lists and calls `cudaMemPrefetchAsync` for each expert's tensor slices. Expert data offset is computed from `nb[2]` (stride between experts in the 3D merged tensor). Prefetches `min(lru_size, 2 * n_expert_used)` experts per layer.

**LRU update** (via eval callback): During graph execution, the ggml scheduler calls the eval callback for each computed tensor. The callback matches tensors named `ffn_moe_topk-{layer}` (shape `[n_expert_used, n_tokens]`, type I32), reads back the expert indices with `ggml_backend_tensor_get`, and updates the LRU. The callback is chained with any user-provided eval callback via `llama_moe_cache_eval_ctx`.

**Stats**: Hit/miss/prefetch counters printed at context destruction.

### 4.5 Context integration (`llama-context.cpp`)

- **Init**: In the constructor, if `params.expert_cache` is true, creates and initializes the `llama_moe_cache`. Falls back gracefully if the model isn't MoE or no prefetch function is found.
- **Per-token flow in `process_ubatch()`**:
  1. `moe_cache->prefetch()` — issue async prefetch hints
  2. Set up eval callback wrapper that chains moe cache + user callback
  3. `graph_compute()` — during execution, the callback updates LRU
- **Cleanup**: Stats printed in destructor.

---

## 5. Tests Included

### Unit test: LRU logic

The LRU data structure can be tested independently:

```cpp
// pseudocode for what tests should verify:

// 1. Cold start — all misses
cache.update_lru(layer=0, experts={3, 5}, count=2);
assert(cache.misses == 2 && cache.hits == 0);

// 2. Repeat access — all hits
cache.update_lru(layer=0, experts={3, 5}, count=2);
assert(cache.hits == 2);

// 3. LRU ordering — most recent at front
assert(cache.lru[0].order.front() == 5);  // 5 was seen last

// 4. Cross-layer independence
cache.update_lru(layer=0, experts={1});
cache.update_lru(layer=1, experts={7});
assert(cache.lru[0].order.front() == 1);
assert(cache.lru[1].order.front() == 7);

// 5. Hit rate calculation
// 2 misses + 2 hits + 2 more = 50% depending on pattern
```

### Integration test: buffer type identity

Verify the managed buffer type passes scheduler checks:

- `ggml_backend_buft_is_cuda(managed_buft)` must return `true`
- `ggml_backend_buffer_is_cuda(managed_buffer)` must return `true`
- `ggml_backend_cuda_device_supports_buft(dev, managed_buft)` must return `true`

### Build test: non-CUDA compilation

The common/ changes must compile cleanly without CUDA:

```bash
cmake -B build-cpu -DGGML_CUDA=OFF
cmake --build build-cpu --target common -j$(nproc)
# must succeed — no CUDA headers in common/
```

---

## 6. End-to-End Test Scenarios

### Scenario 1: Smoke test with small MoE model

Verify basic functionality with OLMoE (small, fast to iterate).

```bash
MODEL="models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"

echo "=== Baseline: static CPU offload ==="
./build/bin/llama-bench -m $MODEL -ngl 99 -ot "exps=CPU" -p 128 -n 64

echo "=== Expert cache ==="
./build/bin/llama-bench -m $MODEL -ngl 99 --expert-cache -p 128 -n 64
```

**Expected**: both run without crash. Expert cache prints stats on exit.

```
Results:
  Baseline pp t/s: ___________
  Baseline tg t/s: ___________
  Expert cache pp t/s: ___________
  Expert cache tg t/s: ___________
  Expert cache stats: ___________
  Notes: ___________
```

### Scenario 2: Performance benchmark with Mistral Small 4

The real target model. Compare token generation speed.

```bash
MODEL="models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf"

echo "=== Baseline: static CPU offload ==="
./build/bin/llama-bench -m $MODEL -ngl 99 -ot "exps=CPU" -p 512 -n 128 -r 3

echo "=== Expert cache ==="
./build/bin/llama-bench -m $MODEL -ngl 99 --expert-cache -p 512 -n 128 -r 3
```

```
Results:
  Baseline pp t/s: ___________
  Baseline tg t/s: ___________
  Expert cache pp t/s: ___________
  Expert cache tg t/s: ___________
  Speedup (tg): ___________x
  Expert cache stats: ___________
  Notes: ___________
```

### Scenario 3: Cache warmup behavior

Generate enough tokens to see the hit rate climb from 0% to steady state.

```bash
MODEL="models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf"

./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
  -p "Write a detailed essay about the history of computing, covering mainframes, personal computers, the internet, mobile computing, and artificial intelligence." \
  -n 500 --seed 42 2>&1 | grep "expert_cache"
```

**Expected**: hit rate should be >80% over a 500-token generation.

```
Results:
  Hit rate: ___________
  Hits: ___________
  Misses: ___________
  Prefetches: ___________
  Notes: ___________
```

### Scenario 4: Correctness comparison

Compare outputs between baseline and expert cache. Small floating point differences are expected (CPU vs GPU reduction order), but output should be coherent.

```bash
MODEL="models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf"
PROMPT="Explain how a neural network learns, step by step."
SEED=42

./build/bin/llama-cli -m $MODEL -ngl 99 -ot "exps=CPU" \
  -p "$PROMPT" -n 100 --seed $SEED 2>/dev/null > /tmp/baseline.txt

./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
  -p "$PROMPT" -n 100 --seed $SEED 2>/dev/null > /tmp/expert_cache.txt

echo "=== Diff ==="
diff /tmp/baseline.txt /tmp/expert_cache.txt || echo "(differences expected due to CPU vs GPU float ops)"

echo "=== Baseline output (last 3 lines) ==="
tail -3 /tmp/baseline.txt

echo "=== Expert cache output (last 3 lines) ==="
tail -3 /tmp/expert_cache.txt
```

```
Results:
  Outputs identical: yes / no
  Both coherent: yes / no
  Notes: ___________
```

### Scenario 5: Long generation stability

Run a long generation to check for crashes, memory leaks, or performance degradation.

```bash
MODEL="models/Mistral-Small-4-Instruct-2506-Q4_K_M.gguf"

nvidia-smi --query-gpu=memory.used --format=csv,noheader > /tmp/vram_before.txt

./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
  -p "Write a comprehensive tutorial about building a web application from scratch." \
  -n 2000 --seed 42 2>&1 | tail -5

nvidia-smi --query-gpu=memory.used --format=csv,noheader > /tmp/vram_after.txt

echo "VRAM before: $(cat /tmp/vram_before.txt)"
echo "VRAM after:  $(cat /tmp/vram_after.txt)"
```

```
Results:
  Completed without crash: yes / no
  VRAM before: ___________
  VRAM after: ___________
  Expert cache stats: ___________
  Any performance degradation over time: ___________
  Notes: ___________
```

### Scenario 6: Non-MoE model regression

Verify `--expert-cache` is a no-op for non-MoE models (should warn and disable).

```bash
# Use any non-MoE model you have
MODEL="models/some-dense-model.gguf"

./build/bin/llama-cli -m $MODEL -ngl 99 --expert-cache \
  -p "Hello" -n 10 2>&1 | grep -i "expert\|moe\|warn"
```

**Expected**: "model is not MoE, expert cache disabled" warning, runs normally.

```
Results:
  Warning printed: yes / no
  Ran without error: yes / no
  Notes: ___________
```

### Scenario 7: Without CUDA (error handling)

Verify clean error when no CUDA backend is available.

```bash
cmake -B build-cpu -DGGML_CUDA=OFF
cmake --build build-cpu --config Release -j$(nproc)

./build-cpu/bin/llama-cli -m models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --expert-cache -p "Hello" -n 10 2>&1
```

**Expected**: error message "requires a CUDA backend with managed memory support", clean exit.

```
Results:
  Error message shown: yes / no
  Clean exit (no crash): yes / no
  Notes: ___________
```
