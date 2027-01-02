#pragma once

#include <torch/all.h>

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block);

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount);

torch::Tensor wvSplitK_int4_g(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_zero_points,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t group_size);

void fused_moe_wvSplitK_int4_gemm(
    const at::Tensor& a, const at::Tensor& w, const at::Tensor& scales,
    at::Tensor& c, const at::Tensor& expert_ids,
    const std::optional<at::Tensor>& sorted_token_ids,
    const int64_t block_size_m, const int64_t top_k, const int64_t CuCount,
    const int64_t group_size);

// RDNA3.5 W4A16 MoE prefill (GEMM1, top_k == 8).
void fused_moe_wmma_int4_gemm(at::Tensor& a, at::Tensor& w, at::Tensor& scales,
                              at::Tensor& c, at::Tensor& sorted_token_ids,
                              at::Tensor& expert_ids, int64_t n_valid_tokens,
                              int64_t top_k, int64_t block_size_m);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

void wvSplitKQ(const at::Tensor& in_a, const at::Tensor& in_b,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount);

torch::Tensor gptq_gemm_rdna3(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              bool use_v2_format);

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales, bool use_v2_format);

void moe_gptq_gemm_rdna3(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk);

std::vector<at::Tensor> qwen4_hc_combine_mix(const at::Tensor& h,
                                             const at::Tensor& block_out,
                                             const at::Tensor& inj,
                                             const at::Tensor& norm_w,
                                             const at::Tensor& wd,
                                             const at::Tensor& wu, double eps);

std::vector<at::Tensor> qwen4_hc_up_mix(const at::Tensor& dl,
                                        const at::Tensor& xn,
                                        const at::Tensor& wu);

void paged_attention(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type);
