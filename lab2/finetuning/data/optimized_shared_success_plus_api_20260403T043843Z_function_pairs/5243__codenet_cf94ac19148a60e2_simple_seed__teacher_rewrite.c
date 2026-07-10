/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5243
 * Dataset record id: teacher::codenet_cf94ac19148a60e2_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf94ac19148a60e2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void cut_operation(const int *cards, int p, int c, int *tmp, int *tmp2) {
    int i;
    for (i = 0; i < p - 1; ++i) {
        tmp[i] = cards[i];
    }
    for (i = 0; i < c; ++i) {
        tmp2[i] = cards[p - 1 + i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cut_operation(const int *cards, int p, int c, int *tmp, int *tmp2)
{
    int n1 = p - 1;
    if (n1 > 0) {
        const int32_t *src = (const int32_t *)cards;
        int32_t *dst = (int32_t *)tmp;

        const uintptr_t src_start = (uintptr_t)src;
        const uintptr_t src_end = src_start + (uintptr_t)n1 * (uintptr_t)sizeof(*src);
        const uintptr_t dst_start = (uintptr_t)dst;

        if (dst_start > src_start && dst_start < src_end) {
            for (int i = 0; i < n1; ++i) {
                dst[i] = src[i];
            }
        } else {
            for (int i = 0; i < n1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
                __riscv_vse32_v_i32m1(dst + i, v, vl);
                i += (int)vl;
            }
        }
    }

    if (c > 0) {
        int base = p - 1;
        const int32_t *src2 = (const int32_t *)(cards + base);
        int32_t *dst2 = (int32_t *)tmp2;

        const uintptr_t src2_start = (uintptr_t)src2;
        const uintptr_t src2_end = src2_start + (uintptr_t)c * (uintptr_t)sizeof(*src2);
        const uintptr_t dst2_start = (uintptr_t)dst2;

        if (dst2_start > src2_start && dst2_start < src2_end) {
            for (int i = 0; i < c; ++i) {
                dst2[i] = src2[i];
            }
        } else {
            for (int i = 0; i < c; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(src2 + i, vl);
                __riscv_vse32_v_i32m1(dst2 + i, v, vl);
                i += (int)vl;
            }
        }
    }
}
