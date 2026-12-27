/*
 * mnnx_llm_abi.h
 *
 * LLM C ABI for the mnnx shim. Compiled only when the `llm` Cargo feature is
 * enabled; `mnnx_shim.h` includes this header under `MNNX_LLM`.
 *
 * Ownership and error conventions:
 * - `MnnxLlm`, `MnnxLlmConfig`, `MnnxTokenizer`, and `MnnxVar` are opaque
 *   handles released by their matching `*_destroy` function. Destroy accepts
 *   NULL as a no-op. Using a handle after destruction is undefined.
 * - Functions returning `MnnxStatus` write `MNNX_OK` or a negative shim status
 *   code (see `MnnxStatus` in `mnnx_core_abi.h`). Positive MNN error codes are
 *   not returned directly by the LLM entries; failures map to
 *   `MNNX_ERROR_OPERATION_FAILED` or `MNNX_ERROR_INTERNAL`. NULL pointers map
 *   to `MNNX_ERROR_NULL_POINTER`; invalid values, lengths, or integer ranges
 *   map to `MNNX_ERROR_INVALID_ARGUMENT`; calls made before `mnnx_llm_load`
 *   where MNN requires loaded state map to `MNNX_ERROR_INVALID_STATE`; image
 *   decode failures map to `MNNX_ERROR_MEDIA_DECODE`.
 * - Handle-creating functions (`mnnx_llm_create`, `mnnx_llm_config_create`,
 *   `mnnx_llm_config_clone`, `mnnx_llm_config_retain`, `mnnx_tokenizer_create`,
 *   `mnnx_tokenizer_create_from_model`) return a handle on success or NULL on
 *   failure and write the status through the non-NULL `status` out-parameter.
 *   A NULL `status` pointer always causes the function to return NULL.
 * - `MnnxLlmBuffer` and `MnnxTokenBuffer` are owned value buffers. Output
 *   functions initialize the struct, allocate `data` with the C allocator, and
 *   leave `size` as the element count. On success `data` is non-NULL even when
 *   `size` is zero; byte buffers are additionally NUL-terminated at
 *   `data[size]` (the terminator is not counted in `size`). Release a buffer
 *   with `mnnx_llm_buffer_free` / `mnnx_token_buffer_free`, which accept NULL
 *   and zero the struct. Do not reuse a populated struct without freeing it
 *   first; output functions overwrite `data` and `size`.
 * - Every entry contains C++ exceptions. No exception crosses this boundary.
 * - Input arrays (`tokens`, `messages`, media entries) are only read during
 *   the call. String arguments are NUL-terminated UTF-8 byte strings; the shim
 *   validates pointer presence only. Path validation and UTF-8 checks are done
 *   by the Rust layer.
 */

#ifndef MNNX_LLM_ABI_H
#define MNNX_LLM_ABI_H

#include "mnnx_core_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MnnxLlm MnnxLlm;
typedef struct MnnxLlmConfig MnnxLlmConfig;
typedef struct MnnxTokenizer MnnxTokenizer;
typedef struct MnnxVar MnnxVar;

/* Owned byte buffer. `data` is NUL-terminated at `data[size]`. */
typedef struct MnnxLlmBuffer {
    uint8_t* data;
    size_t size;
} MnnxLlmBuffer;

/* Owned token buffer holding `size` i32 token ids. */
typedef struct MnnxTokenBuffer {
    int32_t* data;
    size_t size;
} MnnxTokenBuffer;

void mnnx_llm_buffer_free(MnnxLlmBuffer* buffer);
void mnnx_token_buffer_free(MnnxTokenBuffer* buffer);

typedef struct MnnxChatMessage {
    const char* role;
    const char* content;
} MnnxChatMessage;

typedef struct MnnxLlmCapabilities {
    uint8_t vision;
    uint8_t audio;
    uint8_t talker;
} MnnxLlmCapabilities;

/*
 * Scalar snapshot of MNN's `LlmContext` taken under its mutex. `current_token`
 * is MNN's raw value (negative means no current token); `status` is MNN's raw
 * `LlmStatus` value (-1..=5).
 */
typedef struct MnnxLlmContext {
    int32_t prompt_len;
    int32_t gen_seq_len;
    int32_t all_seq_len;
    int64_t load_us;
    int64_t vision_us;
    int64_t audio_us;
    int64_t prefill_us;
    int64_t decode_us;
    int64_t sample_us;
    int64_t ttfa_us;
    float pixels_mp;
    float audio_input_s;
    int32_t current_token;
    int32_t status;
} MnnxLlmContext;

/* Media kinds for `MnnxLlmMediaInput`. */
typedef enum MnnxLlmMediaKind {
    MNNX_LLM_MEDIA_IMAGE_PATH = 0,
    MNNX_LLM_MEDIA_IMAGE_RGB8 = 1,
    MNNX_LLM_MEDIA_IMAGE_ENCODED = 2,
    MNNX_LLM_MEDIA_AUDIO_WAV_PATH = 3,
    MNNX_LLM_MEDIA_AUDIO_PCM_F32 = 4
} MnnxLlmMediaKind;

/*
 * One media input. Only the fields for `kind` are read:
 * - IMAGE_PATH / AUDIO_WAV_PATH: `path`
 * - IMAGE_RGB8: `width`, `height`, `bytes`, `byte_count`
 *   (`byte_count` must equal width * height * 3)
 * - IMAGE_ENCODED: `bytes`, `byte_count`
 * - AUDIO_PCM_F32: `samples`, `sample_count` (all samples must be finite)
 */
typedef struct MnnxLlmMediaInput {
    int32_t kind;
    const char* path;
    uint32_t width;
    uint32_t height;
    const uint8_t* bytes;
    size_t byte_count;
    const float* samples;
    size_t sample_count;
} MnnxLlmMediaInput;

/*
 * Keyed media prompt matching MNN's `MultimodalPrompt`. Image and audio keys
 * are paired with the corresponding input entries by index. `prompt_template`
 * must be non-NULL; counts of zero allow NULL key/input arrays.
 */
typedef struct MnnxLlmMediaPrompt {
    const char* prompt_template;
    const char* const* image_keys;
    const MnnxLlmMediaInput* images;
    size_t image_count;
    const char* const* audio_keys;
    const MnnxLlmMediaInput* audios;
    size_t audio_count;
} MnnxLlmMediaPrompt;

/* ---- LlmConfig ---- */

MnnxLlmConfig* mnnx_llm_config_create(const char* path, MnnxStatus* status);
/* Returns a handle sharing the config snapshot held by `llm`. All snapshot
 * reads and merges are serialized by a mutex shared with the `MnnxLlm`. */
MnnxLlmConfig* mnnx_llm_config_clone(const MnnxLlm* llm, MnnxStatus* status);
/* Returns another handle sharing the same config snapshot (reference inc). */
MnnxLlmConfig* mnnx_llm_config_retain(const MnnxLlmConfig* config,
                                      MnnxStatus* status);
void mnnx_llm_config_destroy(MnnxLlmConfig* config);
MnnxStatus mnnx_llm_config_dump(const MnnxLlmConfig* config,
                                MnnxLlmBuffer* out_json);

MnnxStatus mnnx_llm_config_sampler_type(const MnnxLlmConfig* config,
                                        MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_temperature(const MnnxLlmConfig* config,
                                       float* out_value);
MnnxStatus mnnx_llm_config_top_k(const MnnxLlmConfig* config,
                                 int32_t* out_value);
MnnxStatus mnnx_llm_config_top_p(const MnnxLlmConfig* config, float* out_value);
MnnxStatus mnnx_llm_config_min_p(const MnnxLlmConfig* config, float* out_value);
MnnxStatus mnnx_llm_config_tfs_z(const MnnxLlmConfig* config, float* out_value);
MnnxStatus mnnx_llm_config_typical(const MnnxLlmConfig* config,
                                   float* out_value);
MnnxStatus mnnx_llm_config_repetition_penalty(const MnnxLlmConfig* config,
                                              float* out_value);
MnnxStatus mnnx_llm_config_presence_penalty(const MnnxLlmConfig* config,
                                            float* out_value);
MnnxStatus mnnx_llm_config_frequency_penalty(const MnnxLlmConfig* config,
                                             float* out_value);
MnnxStatus mnnx_llm_config_penalty_window(const MnnxLlmConfig* config,
                                          int32_t* out_value);
MnnxStatus mnnx_llm_config_ngram(const MnnxLlmConfig* config,
                                 int32_t* out_value);
MnnxStatus mnnx_llm_config_ngram_factor(const MnnxLlmConfig* config,
                                        float* out_value);
MnnxStatus mnnx_llm_config_penalty_sampler(const MnnxLlmConfig* config,
                                           MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_max_new_tokens(const MnnxLlmConfig* config,
                                          int32_t* out_value);
MnnxStatus mnnx_llm_config_max_all_tokens(const MnnxLlmConfig* config,
                                          int32_t* out_value);
MnnxStatus mnnx_llm_config_system_prompt(const MnnxLlmConfig* config,
                                         MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_tokenizer_file(const MnnxLlmConfig* config,
                                          MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_model_type(const MnnxLlmConfig* config,
                                      MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_is_visual(const MnnxLlmConfig* config,
                                     bool* out_value);
MnnxStatus mnnx_llm_config_is_audio(const MnnxLlmConfig* config,
                                    bool* out_value);
MnnxStatus mnnx_llm_config_has_talker(const MnnxLlmConfig* config,
                                      bool* out_value);
MnnxStatus mnnx_llm_config_use_template(const MnnxLlmConfig* config,
                                        bool* out_value);
MnnxStatus mnnx_llm_config_reuse_kv(const MnnxLlmConfig* config,
                                    bool* out_value);
MnnxStatus mnnx_llm_config_prompt_cache(const MnnxLlmConfig* config,
                                        bool* out_value);
MnnxStatus mnnx_llm_config_kvcache_mmap(const MnnxLlmConfig* config,
                                        bool* out_value);
MnnxStatus mnnx_llm_config_prefix_cache_path(const MnnxLlmConfig* config,
                                             MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_tmp_path(const MnnxLlmConfig* config,
                                    MnnxLlmBuffer* out_value);
MnnxStatus mnnx_llm_config_attention_mode(const MnnxLlmConfig* config,
                                          int32_t* out_value);

/* ---- Llm ---- */

MnnxLlm* mnnx_llm_create(const char* config_path, MnnxStatus* status);
void mnnx_llm_destroy(MnnxLlm* llm);
MnnxStatus mnnx_llm_load(MnnxLlm* llm);
/*
 * Applies `content` through MNN's `Llm::set_config` and merges the accepted
 * JSON patch into the wrapper's config snapshot using MNN's `ujson`, guarded
 * by the snapshot mutex shared with config handles.
 */
MnnxStatus mnnx_llm_set_config(MnnxLlm* llm, const char* content);
MnnxStatus mnnx_llm_dump_config(MnnxLlm* llm, MnnxLlmBuffer* out_json);
MnnxStatus mnnx_llm_capabilities(const MnnxLlm* llm,
                                 MnnxLlmCapabilities* out_capabilities);

MnnxStatus mnnx_llm_reset(MnnxLlm* llm);
/* `end_with` may be NULL to leave MNN's existing setting untouched. */
MnnxStatus mnnx_llm_generate_init(MnnxLlm* llm, const char* end_with);
/*
 * Token input for forward/generate: token ids must be non-negative and
 * decodable by MNN's tokenizer (model vocabulary bound). Invalid ids return
 * MNNX_ERROR_INVALID_ARGUMENT before MNN indexes the embedding table.
 */
MnnxStatus mnnx_llm_forward(MnnxLlm* llm, const int32_t* tokens,
                            size_t token_count, bool is_prefill,
                            MnnxVar** out_logits);
/*
 * MNN `Llm::sample(logits, offset, size)` with validated range semantics:
 * negative offset/size and out-of-bounds ranges are rejected; other values are
 * forwarded to MNN, whose `offset && size` condition samples the full tensor
 * when either value is zero. A negative MNN result is an error.
 */
MnnxStatus mnnx_llm_sample(MnnxLlm* llm, const MnnxVar* logits,
                           int32_t offset, int32_t size, int32_t* out_token);
/*
 * Negative `max_new_tokens` maps to MNN's default (-1). MNN error statuses
 * after the call return MNNX_ERROR_OPERATION_FAILED instead of empty results.
 */
MnnxStatus mnnx_llm_generate(MnnxLlm* llm, const int32_t* tokens,
                             size_t token_count, int32_t max_new_tokens,
                             MnnxTokenBuffer* out_tokens);
/*
 * MNN's stateful continuation form `Llm::generate(int max_token)`: advances
 * the current generation strategy from logits left by a prior prefill-only
 * `response`/`generate` call and writes any output through MNN's current
 * context ostream. Negative `max_new_tokens` is rejected; `0` verifies MNN's
 * continuation precondition and performs no generation (MNN marks the status
 * `MAX_TOKENS_FINISHED`). Returns INVALID_STATE when no prior prefill logits
 * exist or the context is at the start of a sequence. MNN error statuses after
 * the call return MNNX_ERROR_OPERATION_FAILED instead of success.
 */
MnnxStatus mnnx_llm_generate_continuation(MnnxLlm* llm,
                                          int32_t max_new_tokens);
MnnxStatus mnnx_llm_is_stop(MnnxLlm* llm, int32_t token, bool* out_stop);
MnnxStatus mnnx_llm_stoped(MnnxLlm* llm, bool* out_stoped);

MnnxStatus mnnx_llm_tokenizer_encode(MnnxLlm* llm, const char* text,
                                     bool add_special_tokens,
                                     MnnxTokenBuffer* out_tokens);
/*
 * Validates prompt structure and input descriptors first, then requires loaded
 * state before decoding materializing media; MNN error statuses after encoding
 * return MNNX_ERROR_OPERATION_FAILED.
 */
MnnxStatus mnnx_llm_tokenizer_encode_multimodal(
    MnnxLlm* llm, const MnnxLlmMediaPrompt* prompt, bool add_special_tokens,
    MnnxTokenBuffer* out_tokens);
MnnxStatus mnnx_llm_tokenizer_decode(MnnxLlm* llm, int32_t token,
                                     MnnxLlmBuffer* out_bytes);

MnnxStatus mnnx_llm_has_chat_template(const MnnxLlm* llm, bool* out_has);
MnnxStatus mnnx_llm_apply_chat_template(const MnnxLlm* llm,
                                        const char* user_content,
                                        MnnxLlmBuffer* out_text);
MnnxStatus mnnx_llm_apply_chat_template_messages(
    const MnnxLlm* llm, const MnnxChatMessage* messages, size_t message_count,
    MnnxLlmBuffer* out_text);

MnnxStatus mnnx_llm_context(const MnnxLlm* llm, MnnxLlmContext* out_context);
MnnxStatus mnnx_llm_history_tokens(const MnnxLlm* llm,
                                   MnnxTokenBuffer* out_tokens);
MnnxStatus mnnx_llm_output_tokens(const MnnxLlm* llm,
                                  MnnxTokenBuffer* out_tokens);
MnnxStatus mnnx_llm_current_history(const MnnxLlm* llm, size_t* out_count);
/* `begin` must not exceed `end`; range semantics are MNN's. */
MnnxStatus mnnx_llm_erase_history(MnnxLlm* llm, size_t begin, size_t end);
/*
 * Status callback for MNN response output. The shim invokes it synchronously
 * from a custom `std::streambuf` as MNN writes bytes. `data` points to `size`
 * bytes valid only for the call (never NULL when `size` is non-zero). Returning
 * `false` stops later callback invocations; MNN generation still completes.
 * The callback must not let C++ exceptions escape.
 */
typedef bool (*MnnxLlmOutputCallback)(void* user_data,
                                      const uint8_t* data,
                                      size_t size);

/*
 * MNN `Llm::response` overloads.
 *
 * - If `out_text != NULL`, the shim resets it and copies every byte MNN wrote,
 *   including `end_with`. If both `callback` and `out_text` are NULL, a NULL
 *   `std::ostream*` is passed to MNN (output discarded). If `callback != NULL`,
 *   it is invoked in MNN write order; buffered and callback paths do not
 *   double-write.
 * - `end_with == NULL` is passed through unchanged. MNN's token/text/multimodal
 *   response overloads replace NULL with "\n"; `mnnx_llm_response_messages`
 *   forwards it to MNN's ChatMessages response, whose prompt-cache delta branch
 *   keeps the prior `LlmContext::end_with`. Pass "" to suppress the newline.
 * - Negative `max_new_tokens` leaves MNN's configured default in effect.
 * - `mnnx_llm_response_tokens` validates non-empty tokens, non-negative ids,
 *   and model vocabulary like `mnnx_llm_forward`/`mnnx_llm_generate`.
 * - `mnnx_llm_response_messages` allows empty messages (MNN no-op when loaded).
 * - `mnnx_llm_response_multimodal` validates prompt structure before requiring
 *   loaded state, then materializes media like
 *   `mnnx_llm_tokenizer_encode_multimodal`.
 * - MNN terminal status after the response maps to
 *   `MNNX_ERROR_OPERATION_FAILED` (or `MNNX_ERROR_INVALID_STATE` when not
 *   loaded); NULL pointers map to `MNNX_ERROR_NULL_POINTER`.
 */
MnnxStatus mnnx_llm_response_tokens(
    MnnxLlm* llm, const int32_t* tokens, size_t token_count,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text);
MnnxStatus mnnx_llm_response_text(
    MnnxLlm* llm, const char* text,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text);
MnnxStatus mnnx_llm_response_messages(
    MnnxLlm* llm, const MnnxChatMessage* messages, size_t message_count,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text);
MnnxStatus mnnx_llm_response_multimodal(
    MnnxLlm* llm, const MnnxLlmMediaPrompt* prompt,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text);
/* Forwards MNN's prompt-cache text sync for `messages`. */
MnnxStatus mnnx_llm_sync_prompt_cache(
    MnnxLlm* llm, const MnnxChatMessage* messages, size_t message_count);
/*
 * Forwards `filename` and `flag` to MNN's `Llm::setPrefixCacheFile`. MNN
 * requires `kvcache_mmap=true`; `*out_exists` receives MNN's return value
 * (whether a valid cache file exists). A `false` result is not an error.
 * Callers must follow MNN's prefix-cache sequence: a prefill-only response
 * (`max_new_tokens == 0`) for the cached base prefix before suffix responses.
 * Calling a normal response directly when a valid cache file exists is not a
 * supported MNN sequence.
 */
MnnxStatus mnnx_llm_set_prefix_cache_file(
    MnnxLlm* llm, const char* filename, int32_t flag, bool* out_exists);
/*
 * Clears MNN's prefix-cache bookkeeping (`Llm::prefixCacheMode`/filename/call
 * counters, pending erase and cached prompt text) and resets KVMeta's pending
 * prefix fields without touching live KV. Requires loaded state. Callers reset
 * or re-prefill the KV afterwards.
 */
MnnxStatus mnnx_llm_reset_prefix_cache_state(MnnxLlm* llm);
/*
 * Writes MNN's current KV/linear-attention state under MNN's captured
 * `prefix_cache_path` as a complete prefix-cache group named `filename`. The
 * files follow MNN's `<filename>_<layer>.k/.v` layout with `_sync.k`/
 * `_sync.v` markers and carry a compact `mnnx-snapshot-v1` layout/token
 * metadata line in the markers, so both MNN's own reader and
 * `mnnx_llm_load_prefix_cache_file` can restore the state. Requires a loaded
 * model, `kvcache_mmap=true`, inactive prefix state, no pending erase/append,
 * a supported layout, initialized disk-backed active KV for full-attention
 * layers (or initialized linear state for linear layers), and no `ple_ngram`
 * config. Returns INVALID_STATE for uninitialized/memory-backed active state
 * and OPERATION_FAILED for unsupported layouts/quantization, `ple_ngram`, or
 * write failures. The caller owns `filename` and its disk lifecycle; existing
 * files for `filename` are overwritten.
 */
MnnxStatus mnnx_llm_save_prefix_cache_file(MnnxLlm* llm,
                                           const char* filename);
/*
 * Reports whether the loaded model's supported prefix-cache layout includes
 * linear attention layers. Uses MNN's own cached layout inspection (shared KV
 * layers are excluded from prefix layers and supported). A linear-attention
 * state is only valid at the exact token count written by
 * `mnnx_llm_save_prefix_cache_file`, so callers cannot restore an arbitrary
 * shorter prefix of such a snapshot. Requires loaded state and a supported
 * cache layout.
 */
MnnxStatus mnnx_llm_prefix_cache_has_linear_attention(
    const MnnxLlm* llm, bool* out_has_linear_attention);
/*
 * Restores MNN's active KV and linear-attention state from a prefix-cache
 * group written by `mnnx_llm_save_prefix_cache_file` (or MNN's own prefix
 * write path, whose empty sync markers are accepted as legacy snapshots
 * without metadata checks). `base_tokens` supplies the exact `base_count`
 * token history represented by the snapshot; after success, normal token
 * responses continue from `base_count` without MNN's PendingRead copy pass.
 * For mnnx snapshots, validates `_sync` markers and layout/token metadata
 * (mismatched layout/token count returns OPERATION_FAILED; linear-attention
 * snapshots require `base_count == saved_tokens`; full-attention snapshots
 * allow shorter prefixes). Snapshot files remain unchanged; active KV uses
 * copied files under MNN's captured `tmp_path`. Returns INVALID_STATE when
 * layout is unsupported/quantized/uninitialized, `kvcache_mmap=false`,
 * captured tmp path is empty, `ple_ngram` is configured, or prefix mode is
 * active (callers may fall back to `mnnx_llm_set_prefix_cache_file`), and
 * OPERATION_FAILED for missing/invalid/mismatched snapshot files.
 */
MnnxStatus mnnx_llm_load_prefix_cache_file(
    MnnxLlm* llm, const char* filename, const int32_t* base_tokens,
    size_t base_count);
/*
 * Forwards KV-cache add/remove counts and `reserve` pairs `(begin, count)` to
 * MNN's `Llm::setKVCacheInfo`. `reserve_pair_count` is the number of pairs and
 * `reserve` holds `2 * reserve_pair_count` i32 values. The shim copies the
 * values into stable `MnnxLlm` storage because MNN stores the `int*` in its KV
 * metadata until the next forward/sync.
 */
MnnxStatus mnnx_llm_set_kv_cache_info(
    MnnxLlm* llm, size_t add, size_t remove,
    const int32_t* reserve, size_t reserve_pair_count);
/* `stage` is MNN's `Llm::Stage`: 0 = Prefill, 1 = Decode. */
MnnxStatus mnnx_llm_switch_mode(MnnxLlm* llm, int32_t stage);
MnnxStatus mnnx_llm_reuse_kv(const MnnxLlm* llm, bool* out_reuse);

/* ---- Standalone Tokenizer ---- */

/* Raw MNN tokenizer file; embedded templates are preserved. */
MnnxTokenizer* mnnx_tokenizer_create(const char* path, MnnxStatus* status);
/* MNN config + tokenizer + MNN chat template setup glue. */
MnnxTokenizer* mnnx_tokenizer_create_from_model(const char* path,
                                                MnnxStatus* status);
void mnnx_tokenizer_destroy(MnnxTokenizer* tokenizer);
MnnxStatus mnnx_tokenizer_system_prompt(const MnnxTokenizer* tokenizer,
                                        MnnxLlmBuffer* out_value);

MnnxStatus mnnx_tokenizer_encode(MnnxTokenizer* tokenizer, const char* text,
                                 bool add_special_tokens,
                                 MnnxTokenBuffer* out_tokens);
/* Mirrors MNN `Llm::tokenizer_decode` byte-token handling; raw bytes. */
MnnxStatus mnnx_tokenizer_decode(MnnxTokenizer* tokenizer, int32_t token,
                                 MnnxLlmBuffer* out_bytes);
/* Uses MNN's full-sequence `Tokenizer::decode(vector<int>)`; raw bytes. */
MnnxStatus mnnx_tokenizer_decode_many(MnnxTokenizer* tokenizer,
                                      const int32_t* tokens,
                                      size_t token_count,
                                      MnnxLlmBuffer* out_bytes);
MnnxStatus mnnx_tokenizer_is_stop(MnnxTokenizer* tokenizer, int32_t token,
                                  bool* out_stop);
MnnxStatus mnnx_tokenizer_is_special(MnnxTokenizer* tokenizer, int32_t token,
                                     bool* out_special);
MnnxStatus mnnx_tokenizer_has_chat_template(
    const MnnxTokenizer* tokenizer, bool* out_has);
MnnxStatus mnnx_tokenizer_chat_template(const MnnxTokenizer* tokenizer,
                                        MnnxLlmBuffer* out_text);
MnnxStatus mnnx_tokenizer_chat_template_eos(const MnnxTokenizer* tokenizer,
                                            MnnxLlmBuffer* out_text);
MnnxStatus mnnx_tokenizer_set_chat_template(MnnxTokenizer* tokenizer,
                                            const char* chat_template,
                                            const char* eos,
                                            const char* context_json);
MnnxStatus mnnx_tokenizer_set_chat_template_context(
    MnnxTokenizer* tokenizer, const char* context_json);
MnnxStatus mnnx_tokenizer_apply_chat_template_messages(
    const MnnxTokenizer* tokenizer, const MnnxChatMessage* messages,
    size_t message_count, bool add_generation_prompt, MnnxLlmBuffer* out_text);
MnnxStatus mnnx_tokenizer_apply_chat_template_user(
    const MnnxTokenizer* tokenizer, const char* user_content,
    const char* system_prompt, MnnxLlmBuffer* out_text);

/* ---- Express VARP handle ---- */

void mnnx_var_destroy(MnnxVar* var);
MnnxStatus mnnx_var_clone(const MnnxVar* var, MnnxVar** out_var);
/*
 * Two-call shape query: pass `dims == NULL` and `capacity == 0` to receive
 * the rank through `out_rank`; pass a buffer with `capacity >= rank` to copy
 * the dimensions. A non-NULL `dims` with `capacity < rank` is rejected.
 */
MnnxStatus mnnx_var_shape(const MnnxVar* var, int32_t* out_dims,
                          size_t capacity, int32_t* out_rank);
MnnxStatus mnnx_var_dtype(const MnnxVar* var, MnnxDType* out_dtype);
/*
 * Maps MNN Express `Dimensionformat` to `MnnxDimensionType`:
 * NHWC -> MNNX_DIMENSION_TENSORFLOW, NCHW -> MNNX_DIMENSION_CAFFE,
 * NC4HW4 -> MNNX_DIMENSION_CAFFE_C4.
 */
MnnxStatus mnnx_var_layout(const MnnxVar* var, int32_t* out_layout);
MnnxStatus mnnx_var_element_count(const MnnxVar* var, size_t* out_count);
/*
 * Returns a borrowed float32 mapping of the variable. The pointer remains
 * valid while the underlying MNN variable stays alive (through this handle or
 * any clone sharing it). Rejects non-float32 data.
 */
MnnxStatus mnnx_var_read_f32(MnnxVar* var, const float** out_data);

#ifdef __cplusplus
}
#endif

#endif /* MNNX_LLM_ABI_H */
