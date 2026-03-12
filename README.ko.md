# Qwen3.5-397B-A17B INT4 — Dual DGX Spark TP2 서빙

> **이 리포지토리는 [spark_vllm_docker](https://github.com/JungkwanBan/spark_vllm_docker)로 통합되었습니다.**
> 향후 업데이트는 통합 리포지토리에서 진행됩니다.

한국어 | **[English](README.md)**

**Qwen3.5-397B-A17B-int4-AutoRound** 모델을 두 대의 NVIDIA DGX Spark (GB10) 노드에서 vLLM + Ray 기반 텐서 병렬로 분산 추론하는 구성입니다. 노드 간 200Gbps RoCE 인터커넥트를 사용합니다.

## 하드웨어

| 노드 | 역할 | GPU | 메모리 | 인터커넥트 |
|---|---|---|---|---|
| spark01 | Ray Head + vLLM API | NVIDIA GB10 (Blackwell) | 119 GiB 통합 메모리 | 200Gbps RoCE |
| spark02 | Ray Worker | NVIDIA GB10 (Blackwell) | 119 GiB 통합 메모리 | 200Gbps RoCE |

## 소프트웨어 스택

| 구성요소 | 버전 |
|---|---|
| 베이스 이미지 | NGC PyTorch 26.01 |
| vLLM | 0.17.0rc1.dev99 (커스텀 빌드) |
| PyTorch | 2.10.0a0 |
| CUDA | 13.1 |
| NCCL | 2.29 |
| Python | 3.12 |
| 양자화 | AutoRound INT4 (Marlin 커널) |
| Attention | FlashInfer |

## 빠른 시작

### 0. Docker 이미지 빌드

공개 저장소(NGC PyTorch, FlashInfer, vLLM nightly, CUTLASS)에서 이미지를 빌드합니다:

```bash
docker buildx build -t vllm-spark:v020-fi064 --load .
```

빌드 인자를 커스터마이즈할 수 있습니다:

| 인자 | 기본값 | 설명 |
|---|---|---|
| `BUILD_JOBS` | 16 | 병렬 빌드 작업 수 |
| `FLASHINFER_REF` | v0.6.1 | FlashInfer git ref |
| `CUTLASS_REF` | main | CUTLASS git ref |
| `VLLM_VERSION` | 0.17.0rc1.dev212+gc88510083.cu130 | vLLM nightly wheel |
| `TRANSFORMERS_VER` | 5.2.0 | Transformers 버전 |
| `TORCH_CUDA_ARCH_LIST` | 12.1a | 타겟 CUDA 아키텍처 (Blackwell) |

Dockerfile에는 SM121 (Blackwell) FlashInfer 패치, fastsafetensors 멀티노드 수정, Qwen3.5 MoE 호환성 패치, GB10 전용 MoE 튜닝 설정이 포함되어 있습니다.

### 1. 환경 설정

`.env.example`을 `.env`로 복사하고 경로를 수정합니다:

```bash
cp .env.example .env
# MODEL_PATH, 네트워크 IP 등을 수정
```

### 2. Worker 시작 (spark02에서)

```bash
docker compose --profile worker up -d
```

### 3. Head 시작 (spark01에서)

```bash
docker compose --profile head up -d
```

Head 노드는 Worker가 Ray 클러스터에 참여할 때까지 자동으로 대기한 후 vLLM을 시작합니다.

### 4. 확인

```bash
curl http://spark01:8000/health
```

## 아키텍처

```
spark01 (head)                    spark02 (worker)
┌─────────────────────┐          ┌─────────────────────┐
│  Ray Head (6379)    │          │  Ray Worker          │
│  vLLM API (:8000)   │◄────────►│                      │
│  GB10 GPU            │ 200Gbps │  GB10 GPU            │
│  TP rank 0           │  RoCE   │  TP rank 1           │
└─────────────────────┘          └─────────────────────┘
```

- **텐서 병렬 크기**: 2 (노드당 GPU 1개)
- **실행 백엔드**: Ray (멀티노드)
- **KV Cache**: FP8, Prefix Caching 활성화
- **CUDA Graphs**: 활성화 (FULL + PIECEWISE 모드)

## vLLM 서빙 파라미터

| 파라미터 | 값 |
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

## 벤치마크 결과

[llama-benchy](https://github.com/eugr/llama-benchy) v0.3.4로 측정했습니다.

### 단일 요청 (concurrency=1)

| 테스트 | 처리량 (t/s) | TTFT (ms) |
|---|---|---|
| pp512 | 967 ± 33 | 543 ± 25 |
| pp1024 | 1,349 ± 2 | 776 ± 2 |
| pp2048 | 1,704 ± 9 | 1,224 ± 7 |
| tg128 | 27.0 ± 0.1 | — |

### 동시 요청 — 총 Decode 처리량 (t/s)

| 동시 요청 수 | tg128 총합 | tg128 피크 |
|---|---|---|
| 1 | 27.0 | 28 |
| 2 | 45.3 | 52 |
| 4 | 60~67 | 85~88 |
| 8 | 59~91 | 152~160 |

## 성능 튜닝 내역

초기 설정 대비 적용한 최적화:

| 변경 사항 | 효과 |
|---|---|
| `--enforce-eager` 제거 (CUDA Graph 활성화) | Decode 지연 개선, 메모리 절약 (-0.78 ~ -1.17 GiB) |
| `--enable-prefix-caching` | 반복 시스템 프롬프트의 prefill 생략 |
| `--max-num-seqs` 4 → 8 | 높은 동시성에서 배칭 효율 향상 |
| `--max-num-batched-tokens` 8192 → 16384 | Prefill 처리량 향상 |
| `gpu-memory-utilization` 0.90 | KV cache: 7.54 GiB (head) + 3.87 GiB (worker) |
| `vm.swappiness` 60 → 10 (OS 수준) | 통합 메모리에서 swap 부담 감소 |

### 테스트 후 되돌린 항목

| 변경 사항 | 결과 |
|---|---|
| `NCCL_ALGO=Ring, NCCL_PROTO=Simple` | c1에서 decode -4% 하락; NCCL auto가 이 토폴로지에 더 적합 |

### 알려진 제약 사항

- Ray 백엔드에서 비동기 스케줄링 비활성화 (`mp`/`uni` 백엔드만 지원)
- SymmMemCommunicator: Blackwell (compute 12.1) 미지원
- Custom allreduce: 크로스 노드 통신에서 비활성화

## 시스템 튜닝

DGX Spark에 권장하는 OS 수준 설정:

```bash
# Swap 부담 감소 (통합 메모리)
sudo sysctl -w vm.swappiness=10
echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf

# CPU governor: performance (DGX Spark 기본값)
# Transparent Hugepages: madvise (기본값)
# NUMA balancing: disabled (기본값)
```

## 라이선스

설정 파일은 참고용으로 제공됩니다. 모델은 [Qwen 라이선스](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)를 따릅니다.
