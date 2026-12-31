/*
 * C99 smoke test for libsub_wirefec.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-wirefec-ffi/include \
 *    -L<libdir> -Wl,-rpath,<libdir> -lsub_wirefec -lm \
 *    -o smoke_c_ffi
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_wirefec.h"

int main(void) {
    const char *ver = sub_wirefec_version();
    uint8_t data[10 * 32];
    uint8_t parity[4 * 32];
    uint8_t idxs[10] = {10, 11, 12, 13, 4, 5, 6, 7, 8, 9};
    uint8_t recv[10 * 32];
    uint8_t out[10 * 32];
    uint8_t rq_block[8 * 32];
    uint8_t rq_syms[10 * 32];
    uint32_t rq_esis[10];
    uint8_t *rq_out = NULL;
    size_t rq_out_len = 0;
    SubTetrysHandle *th = NULL;
    uint32_t seq = 0;
    uint32_t first = 0;
    uint32_t wlen = 0;
    uint64_t rseed = 0;
    uint8_t repair[32];
    int32_t rc;
    size_t i;

    if (!ver || strcmp(ver, SUB_WIREFEC_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }

    if (sub_wirefec_rs_encode(10, 4, 32, NULL, parity) != SUB_WIREFEC_ERR_NULL) {
        fprintf(stderr, "smoke: expected ERR_NULL\n");
        return 1;
    }

    for (i = 0; i < sizeof(data); i++) {
        data[i] = (uint8_t)((i * 31U + 7U) & 0xFFU);
    }
    rc = sub_wirefec_rs_encode(10, 4, 32, data, parity);
    if (rc != SUB_WIREFEC_OK) {
        fprintf(stderr, "smoke: rs_encode failed (%d): %s\n", rc, sub_wirefec_last_error());
        return 1;
    }
    memcpy(recv, parity, 4U * 32U);
    memcpy(recv + 4U * 32U, data + 4U * 32U, 6U * 32U);
    rc = sub_wirefec_rs_decode(10, 4, 32, idxs, recv, out);
    if (rc != SUB_WIREFEC_OK || memcmp(out, data, sizeof(data)) != 0) {
        fprintf(stderr, "smoke: rs_decode mismatch (%d): %s\n", rc, sub_wirefec_last_error());
        return 1;
    }

    th = sub_wirefec_tetrys_new(32);
    if (!th) {
        fprintf(stderr, "smoke: tetrys_new failed\n");
        return 1;
    }
    rc = sub_wirefec_tetrys_push_source(th, data, 32, &seq);
    if (rc != SUB_WIREFEC_OK || seq != 0U) {
        sub_wirefec_tetrys_free(th);
        return 1;
    }
    rc = sub_wirefec_tetrys_emit_repair(th, 99ULL, repair, 32, &first, &wlen, &rseed);
    sub_wirefec_tetrys_free(th);
    if (rc != SUB_WIREFEC_OK || first != 0U || wlen != 1U) {
        return 1;
    }

    for (i = 0; i < sizeof(rq_block); i++) {
        rq_block[i] = (uint8_t)((i * 17U + 3U) & 0xFFU);
    }
    for (i = 0; i < 6U; i++) {
        rq_esis[i] = (uint32_t)(i + 2U);
        rc = sub_wirefec_raptorq_encode(rq_block, sizeof(rq_block), 32, rq_esis[i], rq_syms + i * 32U);
        if (rc != SUB_WIREFEC_OK) return 1;
    }
    for (i = 0; i < 4U; i++) {
        rq_esis[6U + i] = (uint32_t)(8U + i);
        rc = sub_wirefec_raptorq_encode(rq_block, sizeof(rq_block), 32, rq_esis[6U + i], rq_syms + (6U + i) * 32U);
        if (rc != SUB_WIREFEC_OK) return 1;
    }
    rc = sub_wirefec_raptorq_decode(8, 32, sizeof(rq_block), rq_esis, rq_syms, 10, &rq_out, &rq_out_len);
    if (rc != SUB_WIREFEC_OK || rq_out_len != sizeof(rq_block) || memcmp(rq_out, rq_block, sizeof(rq_block)) != 0) {
        sub_wirefec_bytes_free(rq_out, rq_out_len);
        return 1;
    }
    sub_wirefec_bytes_free(rq_out, rq_out_len);
    sub_wirefec_bytes_free(NULL, 0);

    printf("smoke_c_ffi: PASS (version %s)\n", ver);
    return 0;
}
