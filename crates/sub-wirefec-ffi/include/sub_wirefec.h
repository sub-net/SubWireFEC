#ifndef SUB_WIREFEC_H
#define SUB_WIREFEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_WIREFEC_VERSION_STRING "0.1.0"

#define SUB_WIREFEC_OK 0
#define SUB_WIREFEC_ERR_NULL 1
#define SUB_WIREFEC_ERR_ARG 2
#define SUB_WIREFEC_ERR_CODEC 3
#define SUB_WIREFEC_ERR_PANIC 4

typedef struct SubTetrysHandle SubTetrysHandle;

const char *sub_wirefec_version(void);
const char *sub_wirefec_last_error(void);
int32_t sub_wirefec_rs_encode(
    uint8_t k,
    uint8_t r,
    size_t symbol_len,
    const uint8_t *data_flat,
    uint8_t *parity_flat
);
int32_t sub_wirefec_rs_decode(
    uint8_t k,
    uint8_t r,
    size_t symbol_len,
    const uint8_t *shard_indices,
    const uint8_t *received_flat,
    uint8_t *out_data_flat
);
SubTetrysHandle *sub_wirefec_tetrys_new(size_t symbol_len);
int32_t sub_wirefec_tetrys_push_source(SubTetrysHandle *h, const uint8_t *symbol, size_t len, uint32_t *out_seq);
int32_t sub_wirefec_tetrys_emit_repair(SubTetrysHandle *h, uint64_t seed, uint8_t *out_sym, size_t len, uint32_t *out_first, uint32_t *out_wlen, uint64_t *out_seed);
void sub_wirefec_tetrys_free(SubTetrysHandle *h);
int32_t sub_wirefec_raptorq_encode(const uint8_t *block, size_t block_len, size_t symbol_len, uint32_t esi, uint8_t *out_sym);
int32_t sub_wirefec_raptorq_decode(size_t k, size_t symbol_len, size_t exact_len, const uint32_t *esis, const uint8_t *syms_flat, size_t count, uint8_t **out_ptr, size_t *out_len);
void sub_wirefec_bytes_free(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* SUB_WIREFEC_H */
