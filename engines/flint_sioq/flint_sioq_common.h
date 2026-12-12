#ifndef FLINT_SIOQ_COMMON_H
#define FLINT_SIOQ_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLINT_MAX_LAYERS 64
#define FLINT_MAX_SEATS  16
#define FLINT_NUM_TAPS   5
#define FLINT_DFLASH_LAYERS 5
#define FLINT_DFLASH_BLOCK  8
#define FLINT_DFLASH_TOPK   16
#define FLINT_DFLASH_RANK   256

typedef struct {
    uint32_t hidden;
    uint32_t layers;
    uint32_t vocab;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t intermediate;
    uint32_t moe_intermediate;
    uint32_t shared_intermediate;
    uint32_t experts;
    uint32_t topk;
    uint32_t window;
    uint32_t max_context;
    float    eps;
    float    rope_theta;
    uint8_t  is_sliding[FLINT_MAX_LAYERS];
    uint8_t  use_rope[FLINT_MAX_LAYERS];
    uint8_t  is_moe[FLINT_MAX_LAYERS];
} flint_config_t;

typedef struct {
    uint32_t tier;       /* SIOQ_TIER_NVFP4 (5), HI8 (17), FP6_E2M3 (20), Q4_G64 (21), Q6_G64 (22), HI6 (23), HI4 (24), BF16 (0) */
    uint32_t scale_mode; /* SIOQ_SCALE_HI_ROW_F16 (11), HI_G128_F16 (12), HI4_G128_U4 (13), HI4_ROW_U4 (15), ... */
    uint32_t rotation;   /* SIOQ_ROT_NONE (0), SIOQ_ROT_H128 (1), SIOQ_ROT_HWIDE (2) */
    uint32_t rows;       /* N (or num_experts * N) */
    uint32_t cols;       /* K */
    uint32_t num_experts;
    uint8_t  tensor_flags; /* SIOQ_TFLAG_{CLASS_B_A16_DECODE,MSE_CLIPPED,SHARED_MOE_SEED} */
    const void *data;    /* device ptr */
    const void *scales;  /* device ptr */
    const void *aux;     /* device ptr (float[] tensor_scale(s) for NVFP4, or hi_super_f16 for HI4) */
    float scale2_host[3];/* cached host copy of 1..3 slice scales for dense stacked NVFP4 */
    uint32_t slice_ends[3]; /* row end boundaries for multi-slice dense stacked NVFP4 */
    uint32_t num_slices;
} flint_linear_t;

typedef struct {
    const uint16_t *input_norm;
    const uint16_t *post_norm;
    const uint16_t *q_norm;
    const uint16_t *k_norm;
    const uint16_t *sinks;
    flint_linear_t  qkv;
    flint_linear_t  o_proj;
    /* Dense layers (L0, L1) */
    flint_linear_t  dense_gu;
    flint_linear_t  dense_down;
    /* MoE layers (L2..L48) */
    const uint16_t *router;     /* BF16 [256, 2048] */
    flint_linear_t  shared_gu;
    flint_linear_t  shared_down;
    flint_linear_t  exp_gate;   /* [256, 512, 2048], aux = float[256] */
    flint_linear_t  exp_up;     /* [256, 512, 2048], aux = float[256] */
    flint_linear_t  exp_down;   /* [256, 2048, 512], aux = float[256] */
} flint_layer_weights_t;

/* Opaque engine handle */
typedef struct flint_engine flint_engine_t;

typedef struct {
    double load_s;
    double prefill_s;
    double decode_s;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t verify_rounds;
    uint32_t accepted_drafts;
    size_t kv_bytes_per_seat;
    size_t swa_kv_bytes_per_seat;
    size_t full_kv_bytes_per_seat;
} flint_stats_t;

/* C API (exported from libflint_sioq.so) */
flint_engine_t *flint_engine_create(const char *sioq_dir,
                                    const char *dflash_dir, /* NULL to disable */
                                    uint32_t max_context,
                                    uint32_t max_seats,
                                    int use_graphs);
flint_engine_t *flint_engine_create_tp(const char *sioq_dir,
                                       const char *dflash_dir, /* NULL to disable */
                                       uint32_t max_context,
                                       uint32_t max_seats,
                                       int use_graphs,
                                       uint32_t tp_size);
void flint_engine_destroy(flint_engine_t *eng);
void flint_engine_reset_seat(flint_engine_t *eng, uint32_t seat);
int  flint_engine_prefill(flint_engine_t *eng, uint32_t seat,
                          const uint32_t *tokens, uint32_t n_tokens,
                          int collect_taps, float *out_logits /* optional [vocab] */);
int  flint_engine_step_greedy(flint_engine_t *eng, uint32_t seat,
                              uint32_t token_id, int collect_taps,
                              uint32_t *out_next_token, float *out_logits /* optional [vocab] */);
int  flint_engine_generate_plain(flint_engine_t *eng, uint32_t seat,
                                 const uint32_t *prompt, uint32_t n_prompt,
                                 uint32_t max_new, int stop_on_eos,
                                 uint32_t *out_tokens, flint_stats_t *out_stats);
int  flint_engine_generate_dflash(flint_engine_t *eng, uint32_t seat,
                                  const uint32_t *prompt, uint32_t n_prompt,
                                  uint32_t max_new, int stop_on_eos,
                                  uint32_t *out_tokens, flint_stats_t *out_stats);
int  flint_engine_generate_concurrent(flint_engine_t *eng, uint32_t n_seats,
                                      const uint32_t *const *prompts, const uint32_t *prompt_lens,
                                      uint32_t max_new, int stop_on_eos,
                                      uint32_t **out_tokens, uint32_t *out_lens,
                                      flint_stats_t *out_stats);
void flint_engine_get_info(const flint_engine_t *eng, flint_stats_t *out_info);
void flint_engine_set_verify_m(flint_engine_t *eng, uint32_t verify_m);

/* SiOQ v0.8 Decoupled .sioq-kv ("SIOQKV01") Async NVMe Prefix Cache API
 * Returns 0 on OK, -2 on key/ABI mismatch (stale file refused), -3 on CRC failure, -1 on miss/IO error. */
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
int  flint_engine_kv_save(flint_engine_t *eng, uint32_t seat, const char *path,
                          uint64_t prefix_hash_lo, uint64_t prefix_hash_hi,
                          uint64_t tokenizer_hash);
int  flint_engine_kv_load(flint_engine_t *eng, uint32_t seat, const char *path,
                          uint64_t prefix_hash_lo, uint64_t prefix_hash_hi,
                          uint64_t tokenizer_hash, uint32_t *out_seat_len);
uint64_t flint_engine_kv_abi_hash(const flint_engine_t *eng);
#else
int  flint_engine_kv_save(flint_engine_t *eng, uint32_t seat,
                          const uint32_t *prefix_tokens, uint32_t n_tokens,
                          uint32_t last_next_token,
                          const char *cache_dir,
                          double *out_ms);
int  flint_engine_kv_load(flint_engine_t *eng, uint32_t seat,
                          const uint32_t *prefix_tokens, uint32_t n_tokens,
                          const char *cache_dir,
                          uint32_t *out_last_next_token,
                          double *out_ms);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FLINT_SIOQ_COMMON_H */
