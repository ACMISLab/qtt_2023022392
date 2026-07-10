/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6205
 * Dataset record id: teacher::codenet_aa5a26dbbe0a2ed4_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aa5a26dbbe0a2ed4_simple_seed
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
void copy_osenbei_flat(int *osenbei, const int *original_osenbei, int R, int C) {
    for (int idx = 0; idx < R * C; idx++) {
        osenbei[idx] = original_osenbei[idx];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_osenbei_flat(int *osenbei, const int *original_osenbei, int R, int C)
{
    int total = R * C;
    if (total <= 0) return;

    const int32_t *src = (const int32_t *)original_osenbei;
    int32_t *dst = (int32_t *)osenbei;

    size_t idx = 0;
    const size_t n = (size_t)total;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - idx);
        vint32m8_t v = __riscv_vle32_v_i32m8(src + idx, vl);
        __riscv_vse32_v_i32m8(dst + idx, v, vl);
        idx += vl;
    }
}
