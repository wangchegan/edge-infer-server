#include <cmath>
#include <string>
#include <vector>

#include "edge_infer/llm_metrics.hpp"
#include "test_framework.hpp"

using namespace edge_infer;

TEST(LlmMetricsTest, KvCacheTypeParsingAndBytesPerElement) {
  KvCacheType t = KvCacheType::kF16;
  EXPECT_TRUE(ParseKvCacheType("fp16", &t));
  EXPECT_EQ(t, KvCacheType::kF16);
  EXPECT_TRUE(ParseKvCacheType("Q8_0", &t));
  EXPECT_EQ(t, KvCacheType::kQ8_0);
  EXPECT_TRUE(ParseKvCacheType("int4", &t));
  EXPECT_EQ(t, KvCacheType::kQ4_0);
  EXPECT_FALSE(ParseKvCacheType("unknown", &t));

  EXPECT_NEAR(KvBytesPerElement(KvCacheType::kF16), 2.0, 1e-6);
  EXPECT_NEAR(KvBytesPerElement(KvCacheType::kQ8_0), 34.0 / 32.0, 1e-6);
  EXPECT_NEAR(KvBytesPerElement(KvCacheType::kQ4_0), 18.0 / 32.0, 1e-6);
}

TEST(LlmMetricsTest, Qwen25GqaKvCacheExactFormula) {
  // Qwen2.5-1.5B-Instruct: 28 layers, 2 KV heads, head_dim=128
  // Per token K+V (F16) = 2 * 28 * 2 * 128 * 2 = 28,672 B = 28 KiB
  // At ctx=2048: 2048 * 28 KiB = 56 MiB exact
  LlmModelArch qwen15b{};
  qwen15b.name = "Qwen2.5-1.5B-Instruct";
  qwen15b.n_layers = 28;
  qwen15b.n_heads = 12;
  qwen15b.n_kv_heads = 2;
  qwen15b.head_dim = 128;

  const uint64_t f16_2k = EstimateKvCacheBytes(qwen15b, 2048, 1, KvCacheType::kF16);
  EXPECT_EQ(f16_2k, 56ULL * 1024ULL * 1024ULL);

  // Q8_0: 256 elems = 8 blocks * 34 B = 272 B per K or V vector
  // 2 * 28 * 2048 * 272 = 31,195,136 B (29.75 MiB, ~46.875% saving vs F16)
  const uint64_t q8_2k = EstimateKvCacheBytes(qwen15b, 2048, 1, KvCacheType::kQ8_0);
  EXPECT_EQ(q8_2k, 2ULL * 28ULL * 2048ULL * 8ULL * 34ULL);

  // Q4_0: 256 elems = 8 blocks * 18 B = 144 B per K or V vector
  // 2 * 28 * 2048 * 144 = 16,515,072 B (15.75 MiB, ~71.875% saving vs F16)
  const uint64_t q4_2k = EstimateKvCacheBytes(qwen15b, 2048, 1, KvCacheType::kQ4_0);
  EXPECT_EQ(q4_2k, 2ULL * 28ULL * 2048ULL * 8ULL * 18ULL);

  // Scales linearly with batch_size
  EXPECT_EQ(EstimateKvCacheBytes(qwen15b, 2048, 4, KvCacheType::kF16), f16_2k * 4ULL);
  EXPECT_EQ(EstimateKvCacheBytes(qwen15b, 0, 1, KvCacheType::kF16), 0ULL);
}

TEST(LlmMetricsTest, MarkdownTablesRenderCleanly) {
  const std::string kv_md =
      FormatKvEstimateTable(GetEdgeLlmPresets(), {512, 2048}, 1);
  EXPECT_TRUE(kv_md.find("Qwen2.5-1.5B-Instruct") != std::string::npos);
  EXPECT_TRUE(kv_md.find("56.0") != std::string::npos);
  EXPECT_TRUE(kv_md.find("-71.9%") != std::string::npos);

  LlmBenchResult row;
  row.label = "qwen2.5-1.5b-q4_k_m.gguf";
  row.kv_type = "q4_0";
  row.ctx_len = 2048;
  row.n_prompt = 128;
  row.n_gen = 128;
  row.vram_weights_delta_mib = 1080.5;
  row.vram_ctx_delta_mib = 160.2;
  row.kv_theoretical_mib = 15.8;
  row.vram_peak_delta_mib = 1245.0;
  row.prefill_ttft_ms = 24.5;
  row.prefill_tps = 5224.0;
  row.decode_tpot_mean_ms = 6.2;
  row.decode_tpot_p99_ms = 6.9;
  row.decode_tps = 161.3;
  row.ok = true;
  const std::string bench_md = FormatLlmBenchMarkdownTable({row});
  EXPECT_TRUE(bench_md.find("161.3") != std::string::npos);
  EXPECT_TRUE(bench_md.find("q4_0") != std::string::npos);
}
