#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edge_infer {

enum class KvCacheType : uint8_t {
  kF16 = 0,
  kQ8_0 = 1,
  kQ4_0 = 2,
};

const char* KvCacheTypeToString(KvCacheType type);
bool ParseKvCacheType(const std::string& name, KvCacheType* out_type);

// Exact storage footprint per element in bytes, accounting for GGML block
// quantization scales (F16: 2B/1, Q8_0: 34B/32, Q4_0: 18B/32).
double KvBytesPerElement(KvCacheType type);

struct LlmModelArch {
  std::string name;
  uint32_t n_layers = 0;
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t n_embd = 0;
  uint64_t n_params = 0;
  uint64_t weights_bytes = 0;
};

// Theoretical Transformer GQA KV Cache footprint in bytes:
//   2 (K & V) * n_layers * n_kv_heads * head_dim * ctx_len * batch_size * bytes_per_elem
// Uses exact GGML block rounding per vector of length (n_kv_heads * head_dim)
// when quantized (Q8_0: 32 elems -> 34 B, Q4_0: 32 elems -> 18 B).
uint64_t EstimateKvCacheBytes(const LlmModelArch& arch, uint32_t ctx_len,
                              uint32_t batch_size, KvCacheType kv_type);

// Built-in architecture presets for common edge LLMs / VLMs.
std::vector<LlmModelArch> GetEdgeLlmPresets();

struct LlmBenchResult {
  std::string label;
  std::string model_path;
  std::string kv_type = "f16";
  bool flash_attn = true;
  bool ok = false;
  std::string error;

  LlmModelArch arch{};
  uint32_t ctx_len = 0;
  uint32_t n_prompt = 0;
  uint32_t n_gen = 0;
  int32_t n_gpu_layers = 0;

  // VRAM lifecycle measured via cudaMemGetInfo (MiB), 0 if CUDA unavailable
  double vram_total_mib = 0.0;
  double vram_baseline_used_mib = 0.0;
  double vram_weights_delta_mib = 0.0;
  double vram_ctx_delta_mib = 0.0;   // KV cache + compute scratchpad delta
  double vram_peak_delta_mib = 0.0;  // total delta from baseline during decode
  double kv_theoretical_mib = 0.0;

  // Timing metrics (mean across timed iterations)
  double load_time_ms = 0.0;
  double prefill_ttft_ms = 0.0;
  double prefill_tps = 0.0;
  double decode_tpot_mean_ms = 0.0;
  double decode_tpot_p50_ms = 0.0;
  double decode_tpot_p95_ms = 0.0;
  double decode_tpot_p99_ms = 0.0;
  double decode_tps = 0.0;
  double e2e_ms = 0.0;

  std::string sample_output;
};

std::string FormatKvEstimateTable(const std::vector<LlmModelArch>& archs,
                                  const std::vector<uint32_t>& ctx_lengths,
                                  uint32_t batch_size = 1);

std::string FormatLlmBenchMarkdownTable(
    const std::vector<LlmBenchResult>& results);

}  // namespace edge_infer
