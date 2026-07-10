/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5216
 * Dataset record id: teacher::codenet_ce908696c5fd87c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce908696c5fd87c0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void copy_osenbei_temp(int h, int w, const _Bool osenbei[10][10001], _Bool temp[10][10001]) {
    int total = h * w;
    const _Bool *src = &osenbei[0][0];
    _Bool *dst = &temp[0][0];
    for (int idx = 0; idx < total; ++idx) {
        dst[idx] = src[idx];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_osenbei_temp(int h, int w, const _Bool osenbei[10][10001], _Bool temp[10][10001])
{
    int total = h * w;
    const _Bool *src = &osenbei[0][0];
    _Bool *dst = &temp[0][0];

    if (total <= 0) return;

    size_t n = (size_t)total;
    const unsigned char *src8 = (const unsigned char *)(const void *)src;
    unsigned char *dst8 = (unsigned char *)(void *)dst;

    while (n) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        vuint8m8_t v = __riscv_vle8_v_u8m8(src8, vl);
        __riscv_vse8_v_u8m8(dst8, v, vl);
        src8 += vl;
        dst8 += vl;
        n -= vl;
    }
}
