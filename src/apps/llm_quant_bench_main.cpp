#include <algorithm>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "edge_infer/llm_metrics.hpp"

#ifdef EDGE_INFER_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#ifdef EDGE_INFER_ENABLE_LLAMA
#include <llama.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>

#include "edge_infer/logger.hpp"
#endif

namespace {

struct LlmCliOptions {
  std::vector<std::string> models;
  std::vector<std::string> kv_types = {"f16"};
  std::vector<uint32_t> ctx_lengths = {2048};
  std::string prompt;
  uint32_t n_prompt = 128;
  uint32_t n_gen = 128;
  int32_t n_gpu_layers = 99;
  int32_t n_threads = 6;
  int iters = 3;
  int warmup = 1;
  bool flash_attn = true;
  bool kv_estimate_only = false;
  bool show_sample = false;
  bool show_help = false;
};

#ifdef EDGE_INFER_ENABLE_LLAMA
using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point a, SteadyClock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

double ComputeMean(const std::vector<double>& vals) {
  if (vals.empty()) {
    return 0.0;
  }
  return std::accumulate(vals.begin(), vals.end(), 0.0) /
         static_cast<double>(vals.size());
}

double ComputePercentile(std::vector<double> sorted_vals, double pct) {
  if (sorted_vals.empty()) {
    return 0.0;
  }
  const double rank =
      (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(rank));
  const size_t hi = std::min(sorted_vals.size() - 1, lo + 1);
  const double frac = rank - static_cast<double>(lo);
  return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}
#endif  // EDGE_INFER_ENABLE_LLAMA

std::vector<std::string> SplitCsv(const std::string& csv) {
  std::vector<std::string> out;
  std::stringstream ss(csv);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) {
      out.push_back(tok);
    }
  }
  return out;
}

std::vector<uint32_t> ParseU32Csv(const std::string& csv) {
  std::vector<uint32_t> out;
  for (const auto& s : SplitCsv(csv)) {
    const unsigned long v = std::stoul(s);
    if (v > 0UL) {
      out.push_back(static_cast<uint32_t>(v));
    }
  }
  return out;
}

void PrintCapabilities() {
  std::cout << "Compiled LLM capabilities:\n"
            << "  - kv cache estimator : ON\n"
            << "  - llama.cpp runtime  : "
#ifdef EDGE_INFER_ENABLE_LLAMA
            << "ON\n"
#else
            << "OFF\n"
#endif
            << "  - CUDA VRAM telemetry: "
#ifdef EDGE_INFER_ENABLE_CUDA
            << "ON\n"
#else
            << "OFF\n"
#endif
            << "\n";
}

void PrintUsage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --kv-estimate            Print theoretical GQA KV cache table and exit\n"
      << "  --models <csv>           Comma-separated .gguf model paths\n"
      << "  --model <path>           Single .gguf model path\n"
      << "  --kv-types <csv>         KV cache types to test: f16,q8_0,q4_0 (default: f16)\n"
      << "  --ctx-list <csv>         Context lengths to test (default: 2048)\n"
      << "  --ctx <int>              Single context length (default: 2048)\n"
      << "  --n-prompt <int>         Target prompt token length (default: 128)\n"
      << "  --n-gen <int>            Tokens to decode per iteration (default: 128)\n"
      << "  --prompt <text>          Custom prompt text (otherwise technical prompt padded to --n-prompt)\n"
      << "  --ngl <int>              GPU layers to offload (default: 99)\n"
      << "  --threads <int>          CPU threads (default: 6)\n"
      << "  --iters <int>            Timed iterations (default: 3)\n"
      << "  --warmup <int>           Warmup iterations (default: 1)\n"
      << "  --no-flash-attn          Disable Flash Attention\n"
      << "  --show-sample            Print generated text snippet per run\n"
      << "  -h, --help               Show this help\n\n";
  PrintCapabilities();
}

bool ParseArgs(int argc, char** argv, LlmCliOptions& opt) {
  auto need_val = [&](int& i, const char* flag, std::string& out) -> bool {
    if (i + 1 >= argc) {
      std::cerr << "Error: missing value for " << flag << "\n";
      return false;
    }
    out = argv[++i];
    return true;
  };
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      std::string val;
      if (arg == "-h" || arg == "--help") {
        opt.show_help = true;
        return true;
      } else if (arg == "--kv-estimate") {
        opt.kv_estimate_only = true;
      } else if (arg == "--model") {
        if (!need_val(i, "--model", val)) return false;
        opt.models.push_back(val);
      } else if (arg == "--models") {
        if (!need_val(i, "--models", val)) return false;
        auto parsed = SplitCsv(val);
        opt.models.insert(opt.models.end(), parsed.begin(), parsed.end());
      } else if (arg == "--kv-types") {
        if (!need_val(i, "--kv-types", val)) return false;
        opt.kv_types = SplitCsv(val);
      } else if (arg == "--ctx") {
        if (!need_val(i, "--ctx", val)) return false;
        opt.ctx_lengths = {static_cast<uint32_t>(std::stoul(val))};
      } else if (arg == "--ctx-list") {
        if (!need_val(i, "--ctx-list", val)) return false;
        opt.ctx_lengths = ParseU32Csv(val);
      } else if (arg == "--n-prompt") {
        if (!need_val(i, "--n-prompt", val)) return false;
        opt.n_prompt = static_cast<uint32_t>(std::stoul(val));
      } else if (arg == "--n-gen") {
        if (!need_val(i, "--n-gen", val)) return false;
        opt.n_gen = static_cast<uint32_t>(std::stoul(val));
      } else if (arg == "--prompt") {
        if (!need_val(i, "--prompt", opt.prompt)) return false;
      } else if (arg == "--ngl") {
        if (!need_val(i, "--ngl", val)) return false;
        opt.n_gpu_layers = static_cast<int32_t>(std::stoi(val));
      } else if (arg == "--threads") {
        if (!need_val(i, "--threads", val)) return false;
        opt.n_threads = static_cast<int32_t>(std::stoi(val));
      } else if (arg == "--iters") {
        if (!need_val(i, "--iters", val)) return false;
        opt.iters = std::max(1, std::stoi(val));
      } else if (arg == "--warmup") {
        if (!need_val(i, "--warmup", val)) return false;
        opt.warmup = std::max(0, std::stoi(val));
      } else if (arg == "--no-flash-attn") {
        opt.flash_attn = false;
      } else if (arg == "--show-sample") {
        opt.show_sample = true;
      } else {
        std::cerr << "Error: unknown argument '" << arg << "'\n";
        return false;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "Error parsing arguments: " << e.what() << "\n";
    return false;
  }
  return true;
}

#ifdef EDGE_INFER_ENABLE_LLAMA
#ifdef EDGE_INFER_ENABLE_CUDA
bool QueryVramUsedMiB(double* out_used_mib, double* out_total_mib) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  constexpr double kMiB = 1024.0 * 1024.0;
  if (out_used_mib != nullptr) {
    *out_used_mib = static_cast<double>(total_bytes - free_bytes) / kMiB;
  }
  if (out_total_mib != nullptr) {
    *out_total_mib = static_cast<double>(total_bytes) / kMiB;
  }
  return true;
}
#else
bool QueryVramUsedMiB(double* out_used_mib, double* out_total_mib) {
  if (out_used_mib != nullptr) *out_used_mib = 0.0;
  if (out_total_mib != nullptr) *out_total_mib = 0.0;
  return false;
}
#endif
#endif  // EDGE_INFER_ENABLE_LLAMA

#ifdef EDGE_INFER_ENABLE_LLAMA

ggml_type ToGgmlType(edge_infer::KvCacheType type) {
  switch (type) {
    case edge_infer::KvCacheType::kF16:
      return GGML_TYPE_F16;
    case edge_infer::KvCacheType::kQ8_0:
      return GGML_TYPE_Q8_0;
    case edge_infer::KvCacheType::kQ4_0:
      return GGML_TYPE_Q4_0;
  }
  return GGML_TYPE_F16;
}

void QuietLlamaLog(ggml_log_level level, const char* text, void* user_data) {
  (void)user_data;
  if (level >= GGML_LOG_LEVEL_ERROR && text != nullptr) {
    std::cerr << text;
  }
}

std::vector<llama_token> BuildPromptTokens(const llama_vocab* vocab,
                                           const std::string& custom_prompt,
                                           uint32_t target_tokens) {
  const std::string base_text =
      custom_prompt.empty()
          ? "Explain in concise engineering points how Linux epoll edge-triggered "
            "I/O, POSIX shared memory zero-copy IPC, dynamic batching, and INT8 "
            "mixed-precision quantization reduce tail latency in edge AI inference "
            "servers running on ARM64 SoCs and mobile GPUs. "
          : custom_prompt;

  auto tokenize = [&](const std::string& text) -> std::vector<llama_token> {
    int32_t n = llama_tokenize(vocab, text.c_str(),
                               static_cast<int32_t>(text.size()), nullptr, 0,
                               true, true);
    if (n < 0) n = -n;
    std::vector<llama_token> toks(static_cast<size_t>(std::max(1, n)));
    const int32_t actual = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()), toks.data(),
        static_cast<int32_t>(toks.size()), true, true);
    if (actual < 0) {
      return {};
    }
    toks.resize(static_cast<size_t>(actual));
    return toks;
  };

  std::vector<llama_token> toks = tokenize(base_text);
  if (toks.empty() || !custom_prompt.empty() || target_tokens == 0) {
    return toks;
  }

  std::vector<llama_token> out;
  out.reserve(target_tokens);
  while (out.size() < target_tokens) {
    const size_t need = static_cast<size_t>(target_tokens) - out.size();
    const size_t take = std::min(need, toks.size());
    out.insert(out.end(), toks.begin(), toks.begin() + static_cast<ptrdiff_t>(take));
  }
  return out;
}

edge_infer::LlmBenchResult RunSingleLlamaBench(const std::string& model_path,
                                               edge_infer::KvCacheType kv_type,
                                               uint32_t ctx_len,
                                               const LlmCliOptions& opt) {
  edge_infer::LlmBenchResult res;
  res.model_path = model_path;
  res.label = std::filesystem::path(model_path).filename().string();
  res.kv_type = edge_infer::KvCacheTypeToString(kv_type);
  res.flash_attn = opt.flash_attn;
  res.ctx_len = ctx_len;
  res.n_gpu_layers = opt.n_gpu_layers;

  double vram_base = 0.0;
  double vram_total = 0.0;
  QueryVramUsedMiB(&vram_base, &vram_total);
  res.vram_baseline_used_mib = vram_base;
  res.vram_total_mib = vram_total;

  llama_model_params mparams = llama_model_default_params();
  mparams.n_gpu_layers = opt.n_gpu_layers;

  const auto t_load0 = SteadyClock::now();
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
  const auto t_load1 = SteadyClock::now();
  res.load_time_ms = ElapsedMs(t_load0, t_load1);

  if (model == nullptr) {
    res.error = "llama_model_load_from_file failed";
    return res;
  }

  double vram_after_model = 0.0;
  QueryVramUsedMiB(&vram_after_model, nullptr);
  res.vram_weights_delta_mib = std::max(0.0, vram_after_model - vram_base);

  const uint32_t n_layers =
      static_cast<uint32_t>(std::max(0, llama_model_n_layer(model)));
  const uint32_t n_heads =
      static_cast<uint32_t>(std::max(0, llama_model_n_head(model)));
  const uint32_t n_kv_heads =
      static_cast<uint32_t>(std::max(0, llama_model_n_head_kv(model)));
  const uint32_t n_embd =
      static_cast<uint32_t>(std::max(0, llama_model_n_embd(model)));
  res.arch.name = res.label;
  res.arch.n_layers = n_layers;
  res.arch.n_heads = n_heads;
  res.arch.n_kv_heads = n_kv_heads;
  res.arch.head_dim = (n_heads > 0) ? (n_embd / n_heads) : 0;
  res.arch.n_embd = n_embd;
  res.arch.n_params = llama_model_n_params(model);
  res.arch.weights_bytes = llama_model_size(model);
  res.kv_theoretical_mib =
      static_cast<double>(
          edge_infer::EstimateKvCacheBytes(res.arch, ctx_len, 1, kv_type)) /
      (1024.0 * 1024.0);

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = ctx_len;
  cparams.n_batch = std::min<uint32_t>(ctx_len, 512U);
  cparams.n_ubatch = std::min<uint32_t>(cparams.n_batch, 512U);
  cparams.n_threads = opt.n_threads;
  cparams.n_threads_batch = opt.n_threads;
  cparams.type_k = ToGgmlType(kv_type);
  cparams.type_v = ToGgmlType(kv_type);
  cparams.flash_attn_type = opt.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                           : LLAMA_FLASH_ATTN_TYPE_DISABLED;

  llama_context* ctx = llama_init_from_model(model, cparams);
  if (ctx == nullptr) {
    llama_model_free(model);
    res.error = "llama_init_from_model failed";
    return res;
  }

  double vram_after_ctx = 0.0;
  QueryVramUsedMiB(&vram_after_ctx, nullptr);
  res.vram_ctx_delta_mib = std::max(0.0, vram_after_ctx - vram_after_model);

  const llama_vocab* vocab = llama_model_get_vocab(model);
  const std::vector<llama_token> prompt_toks =
      BuildPromptTokens(vocab, opt.prompt, opt.n_prompt);
  if (prompt_toks.empty()) {
    llama_free(ctx);
    llama_model_free(model);
    res.error = "Prompt tokenization failed";
    return res;
  }
  if (prompt_toks.size() + opt.n_gen >= ctx_len) {
    llama_free(ctx);
    llama_model_free(model);
    res.error = "n_prompt + n_gen exceeds ctx_len";
    return res;
  }
  res.n_prompt = static_cast<uint32_t>(prompt_toks.size());

  llama_batch_ext* batch = llama_batch_ext_init(ctx);
  if (batch == nullptr) {
    llama_free(ctx);
    llama_model_free(model);
    res.error = "llama_batch_ext_init failed";
    return res;
  }

  llama_sampler* sampler = llama_sampler_init_greedy();

  auto run_once = [&](bool timed, double* out_ttft_ms,
                      std::vector<double>* out_tpot_ms, uint32_t* out_gen_count,
                      std::string* out_text) -> bool {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_sampler_reset(sampler);
    if (out_text != nullptr) out_text->clear();
    if (out_tpot_ms != nullptr) out_tpot_ms->clear();

    const uint32_t chunk_cap = std::max<uint32_t>(1U, cparams.n_batch);
    const auto t_start = SteadyClock::now();

    // Prefill in chunks matching n_batch, requesting logits only on last token
    llama_pos cur_pos = 0;
    const size_t total_p = prompt_toks.size();
    for (size_t off = 0; off < total_p; off += chunk_cap) {
      const size_t count = std::min<size_t>(chunk_cap, total_p - off);
      llama_batch_ext_clear(batch);
      for (size_t i = 0; i < count; ++i) {
        const int32_t bi = llama_batch_ext_add_token(batch, 0, prompt_toks[off + i]);
        if (bi < 0) return false;
        const llama_pos p = cur_pos + static_cast<llama_pos>(i);
        if (!llama_batch_ext_set_pos(batch, bi, &p)) return false;
        const bool want_logits = (off + i + 1 == total_p);
        if (want_logits) {
          if (!llama_batch_ext_set_output_logits(batch, bi, true)) return false;
        }
      }
      if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        return false;
      }
      cur_pos += static_cast<llama_pos>(count);
    }

    // Sample first generated token -> TTFT completes right here
    llama_token next_tok = llama_sampler_sample(sampler, ctx, -1);
    const auto t_first = SteadyClock::now();
    if (timed && out_ttft_ms != nullptr) {
      *out_ttft_ms = ElapsedMs(t_start, t_first);
    }

    uint32_t gen = 0;
    auto append_piece = [&](llama_token tok) {
      if (out_text == nullptr || out_text->size() > 360) return;
      char buf[128];
      const int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
      if (n > 0) {
        out_text->append(buf, static_cast<size_t>(n));
      }
    };

    if (opt.n_gen > 0) {
      append_piece(next_tok);
      ++gen;
    }

    // Decode loop (strict fixed token count when custom_prompt is empty for fair TPOT comparison)
    while (gen < opt.n_gen) {
      if (!opt.prompt.empty() && llama_vocab_is_eog(vocab, next_tok)) {
        break;
      }
      const auto t_tok0 = SteadyClock::now();
      llama_batch_ext_clear(batch);
      const int32_t bi = llama_batch_ext_add_token(batch, 0, next_tok);
      if (bi < 0) return false;
      if (!llama_batch_ext_set_pos(batch, bi, &cur_pos)) return false;
      if (!llama_batch_ext_set_output_logits(batch, bi, true)) return false;
      if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        return false;
      }
      next_tok = llama_sampler_sample(sampler, ctx, -1);
      const auto t_tok1 = SteadyClock::now();
      if (timed && out_tpot_ms != nullptr) {
        out_tpot_ms->push_back(ElapsedMs(t_tok0, t_tok1));
      }
      ++cur_pos;
      append_piece(next_tok);
      ++gen;
    }

    if (out_gen_count != nullptr) *out_gen_count = gen;
    return true;
  };

  // Warmup
  for (int w = 0; w < opt.warmup; ++w) {
    if (!run_once(false, nullptr, nullptr, nullptr, nullptr)) {
      res.error = "Warmup decode failed";
      llama_sampler_free(sampler);
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      return res;
    }
  }

  double peak_vram = vram_after_ctx;
  std::vector<double> ttfts;
  std::vector<double> all_tpots;
  std::vector<double> e2es;
  uint32_t last_gen = 0;
  std::string sample;

  for (int it = 0; it < opt.iters; ++it) {
    double ttft = 0.0;
    std::vector<double> tpots;
    uint32_t gen = 0;
    const auto te0 = SteadyClock::now();
    const bool ok = run_once(true, &ttft, &tpots, &gen,
                             (it == 0 && opt.show_sample) ? &sample : nullptr);
    const auto te1 = SteadyClock::now();
    if (!ok) {
      res.error = "Timed decode failed";
      break;
    }
    ttfts.push_back(ttft);
    all_tpots.insert(all_tpots.end(), tpots.begin(), tpots.end());
    e2es.push_back(ElapsedMs(te0, te1));
    last_gen = gen;

    double cur_used = 0.0;
    if (QueryVramUsedMiB(&cur_used, nullptr)) {
      peak_vram = std::max(peak_vram, cur_used);
    }
  }

  llama_sampler_free(sampler);
  llama_batch_ext_free(batch);
  llama_free(ctx);
  llama_model_free(model);

  if (!res.error.empty()) {
    return res;
  }

  res.n_gen = last_gen;
  res.vram_peak_delta_mib = std::max(0.0, peak_vram - vram_base);
  res.prefill_ttft_ms = ComputeMean(ttfts);
  res.prefill_tps = (res.prefill_ttft_ms > 0.0)
                        ? (static_cast<double>(res.n_prompt) * 1000.0 /
                           res.prefill_ttft_ms)
                        : 0.0;

  std::sort(all_tpots.begin(), all_tpots.end());
  res.decode_tpot_mean_ms = ComputeMean(all_tpots);
  res.decode_tpot_p50_ms = ComputePercentile(all_tpots, 50.0);
  res.decode_tpot_p95_ms = ComputePercentile(all_tpots, 95.0);
  res.decode_tpot_p99_ms = ComputePercentile(all_tpots, 99.0);
  res.decode_tps = (res.decode_tpot_mean_ms > 0.0)
                       ? (1000.0 / res.decode_tpot_mean_ms)
                       : 0.0;
  res.e2e_ms = ComputeMean(e2es);
  res.sample_output = std::move(sample);
  res.ok = true;
  return res;
}

#endif  // EDGE_INFER_ENABLE_LLAMA

}  // namespace

int main(int argc, char** argv) {
  LlmCliOptions opt;
  if (!ParseArgs(argc, argv, opt)) {
    PrintUsage(argv[0]);
    return 1;
  }
  if (opt.show_help) {
    PrintUsage(argv[0]);
    return 0;
  }

  PrintCapabilities();

  if (opt.kv_estimate_only || opt.models.empty()) {
    std::cout << "### Theoretical Edge LLM / VLM GQA KV Cache Footprint\n\n"
              << edge_infer::FormatKvEstimateTable(
                     edge_infer::GetEdgeLlmPresets(),
                     {512, 2048, 4096, 8192}, 1);
    if (!opt.kv_estimate_only && opt.models.empty()) {
      std::cout << "\n(Pass --models <gguf,...> to run real hardware "
                   "benchmarks when built with -DEDGE_INFER_ENABLE_LLAMA=ON.)\n";
    }
    return 0;
  }

#ifndef EDGE_INFER_ENABLE_LLAMA
  std::cerr << "Error: edge_infer_llm_bench was built without llama.cpp "
               "support.\n"
               "Rebuild with -DEDGE_INFER_ENABLE_LLAMA=ON "
               "-DLLAMA_ROOT=/path/to/llama_install\n";
  return 1;
#else
  llama_log_set(QuietLlamaLog, nullptr);
  llama_backend_init();

  std::vector<edge_infer::LlmBenchResult> results;
  for (const auto& model_path : opt.models) {
    for (const auto& kv_str : opt.kv_types) {
      edge_infer::KvCacheType kv_type = edge_infer::KvCacheType::kF16;
      if (!edge_infer::ParseKvCacheType(kv_str, &kv_type)) {
        std::cerr << "Error: invalid KV cache type '" << kv_str
                  << "' (expected f16, q8_0, or q4_0)\n";
        llama_backend_free();
        return 1;
      }
      for (uint32_t ctx_len : opt.ctx_lengths) {
        EI_LOG_INFO("Benchmarking LLM: model=" << model_path
                                               << " kv=" << kv_str
                                               << " ctx=" << ctx_len
                                               << " fa=" << opt.flash_attn);
        auto r = RunSingleLlamaBench(model_path, kv_type, ctx_len, opt);
        if (r.ok) {
          EI_LOG_INFO("  Done: weights=" << r.vram_weights_delta_mib
                                         << " MiB, ctx=" << r.vram_ctx_delta_mib
                                         << " MiB (theo_kv="
                                         << r.kv_theoretical_mib
                                         << " MiB), TTFT=" << r.prefill_ttft_ms
                                         << " ms (" << r.prefill_tps
                                         << " tok/s), TPOT="
                                         << r.decode_tpot_mean_ms << " ms ("
                                         << r.decode_tps << " tok/s)");
          if (opt.show_sample && !r.sample_output.empty()) {
            std::cout << "\n[Sample " << r.label << " / kv=" << r.kv_type
                      << "]: " << r.sample_output << "\n\n";
          }
        } else {
          EI_LOG_ERROR("  Failed: " << r.error);
        }
        results.push_back(std::move(r));
      }
    }
  }

  llama_backend_free();

  std::cout << "\n" << edge_infer::FormatLlmBenchMarkdownTable(results);
  for (const auto& r : results) {
    if (!r.ok) {
      return 2;
    }
  }
  return 0;
#endif
}
