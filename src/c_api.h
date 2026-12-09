#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct InklingEngine InklingEngine;
typedef struct InklingPrefixHandle InklingPrefixHandle;

typedef struct {
    int32_t* out_tokens;          // caller buffer of length >= max_new_tokens
    int32_t  num_generated;
    double   prefill_time_s;
    double   decode_time_s;
    double   ttft_s;
    double   mean_accepted_tokens;
    int32_t  draft_steps;
} InklingGenResult;

typedef struct {
    double gpu_active_gb;
    double gpu_peak_gb;
} InklingMemStats;

typedef struct {
    double attn_proj_ms;
    double attn_core_ms;
    double o_proj_ms;
    double moe_router_ms;
    double moe_w13_ms;
    double moe_w2_ms;
    double ctrl_norm_ms;
    double lm_head_ms;
    double total_ms;
    int32_t steps;
} InklingProfileStats;

InklingEngine* inkling_create(const char* model_dir, int32_t max_seq_len, int32_t prefill_chunk);
void inkling_destroy(InklingEngine* eng);
void inkling_reset_cache(InklingEngine* eng);

int32_t inkling_supports_mtp(InklingEngine* eng);
void inkling_set_mtp_k(InklingEngine* eng, int32_t k);

// Prefill tokens and return last-token FP32 logits into out_logits [200058].
// If capture_ckpts != 0, also writes 6 checkpoint vectors [6 * 2304] into out_ckpts
// in order: visit_5_in, visit_17_in, visit_23_in, visit_29_in, visit_41_in, visit_48_final_norm.
int32_t inkling_prefill_logits(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    float* out_logits,
    int32_t capture_ckpts,
    float* out_ckpts
);

int32_t inkling_incremental_logits(
    InklingEngine* eng,
    const int32_t* prefix_tokens,
    int32_t n_prefix,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    float* out_logits
);

typedef void (*InklingTokenCallback)(const int32_t* toks, int32_t n_toks, void* user_data);

int32_t inkling_generate_greedy(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingGenResult* out_res
);

int32_t inkling_generate_stream(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
);

InklingPrefixHandle* inkling_prepare_prefix_cache(
    InklingEngine* eng,
    const int32_t* prefix_tokens,
    int32_t n_prefix
);
InklingPrefixHandle* inkling_extend_prefix_cache(
    InklingEngine* eng,
    InklingPrefixHandle* old_handle,
    const int32_t* delta_tokens,
    int32_t n_delta
);
void inkling_free_prefix_cache(InklingPrefixHandle* handle);

int32_t inkling_generate_from_prefix(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingGenResult* out_res
);

int32_t inkling_generate_from_prefix_stream(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
);

// Stochastic sampling (temperature > 0, top_p in (0, 1]) with 100% Exact Leviathan Speculative Rejection Sampling!
int32_t inkling_generate_sampled(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingGenResult* out_res
);

int32_t inkling_generate_from_prefix_sampled(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingGenResult* out_res
);

int32_t inkling_generate_sampled_stream(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
);

int32_t inkling_generate_from_prefix_sampled_stream(
    InklingEngine* eng,
    InklingPrefixHandle* handle,
    const int32_t* suffix_tokens,
    int32_t n_suffix,
    int32_t max_new_tokens,
    int32_t use_mtp,
    int32_t stop_on_eos,
    int32_t eos_token_id,
    float temperature,
    float top_p,
    uint64_t seed,
    InklingTokenCallback cb,
    void* user_data,
    InklingGenResult* out_res
);

void inkling_get_mem_stats(InklingEngine* eng, InklingMemStats* out_stats);
void inkling_profile_decode(
    InklingEngine* eng,
    const int32_t* prompt_tokens,
    int32_t n_prompt,
    int32_t n_decode_steps,
    InklingProfileStats* out_prof
);
void inkling_profile_prefill(
    InklingEngine* eng,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t sim_pos_32k
);

#ifdef __cplusplus
}
#endif
