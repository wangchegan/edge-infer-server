#include "edge_infer/llm_metrics.hpp"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <sstream>

namespace edge_infer {

namespace {

std::string ToLowerCopy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string FormatFixed(double val, int prec) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << val;
  return oss.str();
}

uint64_t QuantizedRowBytes(uint64_t elems, KvCacheType kv_type) {
  switch (kv_type) {
    case KvCacheType::kF16:
      return elems * 2ULL;
    case KvCacheType::kQ8_0: {
      // GGML Q8_0: 32 elements -> 2B fp16 scale + 32B int8 quants = 34B/block
      const uint64_t blocks = (elems + 31ULL) / 32ULL;
      return blocks * 34ULL;
    }
    case KvCacheType::kQ4_0: {
      // GGML Q4_0: 32 elements -> 2B fp16 scale + 16B packed 4-bit = 18B/block
      const uint64_t blocks = (elems + 31ULL) / 32ULL;
      return blocks * 18ULL;
    }
  }
  return elems * 2ULL;
}

}  // namespace

const char* KvCacheTypeToString(KvCacheType type) {
  switch (type) {
    case KvCacheType::kF16:
      return "f16";
    case KvCacheType::kQ8_0:
      return "q8_0";
    case KvCacheType::kQ4_0:
      return "q4_0";
  }
  return "f16";
}

bool ParseKvCacheType(const std::string& name, KvCacheType* out_type) {
  if (out_type == nullptr) {
    return false;
  }
  const std::string lower = ToLowerCopy(name);
  if (lower == "f16" || lower == "fp16") {
    *out_type = KvCacheType::kF16;
    return true;
  }
  if (lower == "q8_0" || lower == "q8" || lower == "int8") {
    *out_type = KvCacheType::kQ8_0;
    return true;
  }
  if (lower == "q4_0" || lower == "q4" || lower == "int4") {
    *out_type = KvCacheType::kQ4_0;
    return true;
  }
  return false;
}

double KvBytesPerElement(KvCacheType type) {
  switch (type) {
    case KvCacheType::kF16:
      return 2.0;
    case KvCacheType::kQ8_0:
      return 34.0 / 32.0;
    case KvCacheType::kQ4_0:
      return 18.0 / 32.0;
  }
  return 2.0;
}

uint64_t EstimateKvCacheBytes(const LlmModelArch& arch, uint32_t ctx_len,
                              uint32_t batch_size, KvCacheType kv_type) {
  if (arch.n_layers == 0 || arch.n_kv_heads == 0 || arch.head_dim == 0 ||
      ctx_len == 0 || batch_size == 0) {
    return 0ULL;
  }
  const uint64_t kv_dim =
      static_cast<uint64_t>(arch.n_kv_heads) * static_cast<uint64_t>(arch.head_dim);
  const uint64_t bytes_per_vec = QuantizedRowBytes(kv_dim, kv_type);
  // 2 tensors per layer (K + V) * n_layers * tokens * batch_size
  return 2ULL * static_cast<uint64_t>(arch.n_layers) *
         static_cast<uint64_t>(ctx_len) * static_cast<uint64_t>(batch_size) *
         bytes_per_vec;
}

std::vector<LlmModelArch> GetEdgeLlmPresets() {
  return {
      {"Qwen2.5-1.5B-Instruct (GQA 12:2)", 28, 12, 2, 128, 1536, 1543714304ULL,
       0ULL},
      {"Qwen2-VL-2B (LLM backbone, GQA 12:2)", 28, 12, 2, 128, 1536,
       1543714304ULL, 0ULL},
      {"Qwen2.5-3B-Instruct (GQA 16:2)", 36, 16, 2, 128, 2048, 3085938688ULL,
       0ULL},
      {"Llama-3.2-1B-Instruct (GQA 32:8)", 16, 32, 8, 64, 2048, 1235814432ULL,
       0ULL},
  };
}

std::string FormatKvEstimateTable(const std::vector<LlmModelArch>& archs,
                                  const std::vector<uint32_t>& ctx_lengths,
                                  uint32_t batch_size) {
  std::ostringstream oss;
  oss << "| Model (GQA) | Layers | KV Heads × Head Dim | Ctx Len | Batch "
         "| KV F16 (MiB) | KV Q8_0 (MiB) | KV Q4_0 (MiB) | Q4_0 Saving |\n"
      << "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | "
         ":---: |\n";
  constexpr double kMiB = 1024.0 * 1024.0;
  for (const auto& arch : archs) {
    for (uint32_t ctx : ctx_lengths) {
      const double f16_mib =
          static_cast<double>(
              EstimateKvCacheBytes(arch, ctx, batch_size, KvCacheType::kF16)) /
          kMiB;
      const double q8_mib =
          static_cast<double>(
              EstimateKvCacheBytes(arch, ctx, batch_size, KvCacheType::kQ8_0)) /
          kMiB;
      const double q4_mib =
          static_cast<double>(
              EstimateKvCacheBytes(arch, ctx, batch_size, KvCacheType::kQ4_0)) /
          kMiB;
      const double saving_pct =
          (f16_mib > 0.0) ? ((1.0 - q4_mib / f16_mib) * 100.0) : 0.0;
      oss << "| " << arch.name << " | " << arch.n_layers << " | "
          << arch.n_kv_heads << "×" << arch.head_dim << " | " << ctx << " | "
          << batch_size << " | " << FormatFixed(f16_mib, 1) << " | "
          << FormatFixed(q8_mib, 1) << " | " << FormatFixed(q4_mib, 1) << " | -"
          << FormatFixed(saving_pct, 1) << "% |\n";
    }
  }
  return oss.str();
}

std::string FormatLlmBenchMarkdownTable(
    const std::vector<LlmBenchResult>& results) {
  std::ostringstream oss;
  oss << "| Model / Quant | KV Type | Ctx | Prompt / Gen | Weights ΔVRAM (MiB) "
         "| Ctx+KV ΔVRAM (MiB) | Theo KV (MiB) | Peak ΔVRAM (MiB) "
         "| TTFT (ms) | Prefill (tok/s) | TPOT Mean / P99 (ms) | Decode (tok/s) |\n"
      << "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: "
         "| :---: | :---: | :---: | :---: |\n";

  for (const auto& r : results) {
    if (!r.ok) {
      oss << "| " << r.label << " | " << r.kv_type << " | " << r.ctx_len
          << " | - | - | - | - | - | - | - | ERROR: " << r.error << " | - |\n";
      continue;
    }
    oss << "| " << r.label << " | " << r.kv_type << " | " << r.ctx_len << " | "
        << r.n_prompt << " / " << r.n_gen << " | "
        << FormatFixed(r.vram_weights_delta_mib, 1) << " | "
        << FormatFixed(r.vram_ctx_delta_mib, 1) << " | "
        << FormatFixed(r.kv_theoretical_mib, 1) << " | "
        << FormatFixed(r.vram_peak_delta_mib, 1) << " | "
        << FormatFixed(r.prefill_ttft_ms, 2) << " | "
        << FormatFixed(r.prefill_tps, 1) << " | "
        << FormatFixed(r.decode_tpot_mean_ms, 2) << " / "
        << FormatFixed(r.decode_tpot_p99_ms, 2) << " | **"
        << FormatFixed(r.decode_tps, 1) << "** |\n";
  }
  return oss.str();
}

}  // namespace edge_infer
