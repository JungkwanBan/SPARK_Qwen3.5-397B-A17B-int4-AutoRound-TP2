# Qwen3.5-397B-A17B INT4 — Dual DGX Spark TP2 Serving

> **This repository has been archived and consolidated into [spark_vllm_docker](https://github.com/JungkwanBan/spark_vllm_docker).**
> All future updates will be made in the unified repository.

**[한국어](README.ko.md)** | English

Distributed inference setup for **Qwen3.5-397B-A17B-int4-AutoRound** across two NVIDIA DGX Spark (GB10) nodes using vLLM with Ray-based tensor parallelism over 200Gbps RoCE.

## Hardware

| Node | Role | GPU | Memory | Interconnect |
|---|---|---|---|---|
| spark01 | Ray Head + vLLM API | NVIDIA GB10 (Blackwell) | 119 GiB unified | 200Gbps RoCE |
| spark02 | Ray Worker | NVIDIA GB10 (Blackwell) | 119 GiB unified | 200Gbps RoCE |

## Software Stack

| Component | Version |
|---|---|
| Base Image | NGC PyTorch 26.01 |
| vLLM | 0.17.0rc1.dev99 (custom build) |
| PyTorch | 2.10.0a0 |
| CUDA | 13.1 |
| NCCL | 2.29 |
| Python | 3.12 |
| Quantization | AutoRound INT4 (Marlin kernel) |
| Attention | FlashInfer |

## Quick Start

### 0. Build the Docker Image

The image is built from public repositories (NGC PyTorch, FlashInfer, vLLM nightly, CUTLASS):

```bash
docker buildx build -t vllm-spark:v020-fi064 --load .
```

Build arguments can be customized:

| Argument | Default | Description |
|---|---|---|
| `BUILD_JOBS` | 16 | Parallel build jobs |
| `FLASHINFER_REF` | v0.6.1 | FlashInfer git ref |
| `CUTLASS_REF` | main | CUTLASS git ref |
| `VLLM_VERSION` | 0.17.0rc1.dev212+gc88510083.cu130 | vLLM nightly wheel |
| `TRANSFORMERS_VER` | 5.2.0 | Transformers version |
| `TORCH_CUDA_ARCH_LIST` | 12.1a | Target CUDA arch (Blackwell) |

The Dockerfile includes SM121 (Blackwell) patches for FlashInfer, fastsafetensors multi-node fix, Qwen3.5 MoE compatibility, and GB10-specific MoE tuning configs.

### 1. Configure Environment

Copy `.env.example` to `.env` and adjust paths:

```bash
cp .env.example .env
# Edit MODEL_PATH, network IPs, etc.
```

### 2. Start Worker (on spark02)

```bash
docker compose --profile worker up -d
```

### 3. Start Head (on spark01)

```bash
docker compose --profile head up -d
```

The head node automatically waits for the worker to join the Ray cluster before launching vLLM.

### 4. Verify

```bash
curl http://spark01:8000/health
```

## Architecture

```
spark01 (head)                    spark02 (worker)
┌─────────────────────┐          ┌─────────────────────┐
│  Ray Head (6379)    │          │  Ray Worker          │
│  vLLM API (:8000)   │◄────────►│                      │
│  GB10 GPU            │ 200Gbps │  GB10 GPU            │
│  TP rank 0           │  RoCE   │  TP rank 1           │
└─────────────────────┘          └─────────────────────┘
```

- **Tensor Parallel Size**: 2 (one GPU per node)
- **Executor Backend**: Ray (multi-node)
- **KV Cache**: FP8 with prefix caching enabled
- **CUDA Graphs**: Enabled (FULL + PIECEWISE modes)

## vLLM Serve Parameters

| Parameter | Value |
|---|---|
| `tensor-parallel-size` | 2 |
| `max-model-len` | 32768 |
| `max-num-seqs` | 8 |
| `gpu-memory-utilization` | 0.90 |
| `max-num-batched-tokens` | 16384 |
| `kv-cache-dtype` | fp8 |
| `enable-prefix-caching` | true |
| `reasoning-parser` | qwen3 |
| `tool-call-parser` | qwen3_coder |

## Benchmark Results

Measured with [llama-benchy](https://github.com/eugr/llama-benchy) v0.3.4.

### Single Request (concurrency=1)

| Test | Throughput (t/s) | TTFT (ms) |
|---|---|---|
| pp512 | 967 ± 33 | 543 ± 25 |
| pp1024 | 1,349 ± 2 | 776 ± 2 |
| pp2048 | 1,704 ± 9 | 1,224 ± 7 |
| tg128 | 27.0 ± 0.1 | — |

### Concurrent Requests — Total Decode Throughput (t/s)

| Concurrency | tg128 total | tg128 peak |
|---|---|---|
| 1 | 27.0 | 28 |
| 2 | 45.3 | 52 |
| 4 | 60~67 | 85~88 |
| 8 | 59~91 | 152~160 |

## Performance Tuning Notes

Optimizations applied during tuning (compared to initial defaults):

| Change | Impact |
|---|---|
| Remove `--enforce-eager` (enable CUDA Graphs) | Decode latency improved, memory saved (-0.78 ~ -1.17 GiB) |
| `--enable-prefix-caching` | Repeated system prompts skip prefill |
| `--max-num-seqs` 4 → 8 | Better batching at higher concurrency |
| `--max-num-batched-tokens` 8192 → 16384 | Higher prefill throughput |
| `gpu-memory-utilization` 0.90 | KV cache: 7.54 GiB (head) + 3.87 GiB (worker) |
| `vm.swappiness` 60 → 10 (OS level) | Reduced swap pressure on unified memory |

### Tested but Reverted

| Change | Result |
|---|---|
| `NCCL_ALGO=Ring, NCCL_PROTO=Simple` | -4% decode regression at c1; NCCL auto is better for this topology |

### Known Limitations

- Ray backend disables async scheduling (only `mp`/`uni` support it)
- SymmMemCommunicator not supported on Blackwell (compute 12.1)
- Custom allreduce disabled for cross-node communication

## System Tuning

Recommended OS-level settings for DGX Spark:

```bash
# Reduce swap pressure (unified memory)
sudo sysctl -w vm.swappiness=10
echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf

# CPU governor (already default on DGX Spark)
# Transparent Hugepages: madvise (default)
# NUMA balancing: disabled (default)
```

## License

Configuration files are provided as-is for reference. The model is subject to [Qwen's license](https://huggingface.co/Qwen/Qwen3.5-397B-A17B).
