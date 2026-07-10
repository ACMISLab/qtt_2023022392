/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1466
 * Dataset record id: teacher::codenet_34f21cc7db4e4e4e_simple_seed::grounded_direct_v1
 * sample_id: codenet_34f21cc7db4e4e4e_simple_seed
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
void move_cards_segment(int *cards, const int *tmp, int *tmp2, int p, int c) {
    for (int i = 0; i < c; i++) {
        tmp2[i] = cards[p - 1 + i];
    }
    for (int i = 0; i < c; i++) {
        cards[i] = tmp2[i];
    }
    for (int i = 0; i < p - 1; i++) {
        cards[i + c] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_cards_segment(int *cards, const int *tmp, int *tmp2, int p, int c)
{
    int n1 = c;
    if (n1 > 0) {
        int32_t *dst = (int32_t *)tmp2;
        const int32_t *src = (const int32_t *)(cards + (p - 1));

        uintptr_t dst_start = (uintptr_t)dst;
        uintptr_t src_start = (uintptr_t)src;
        uintptr_t bytes = (uintptr_t)((unsigned)n1 * (unsigned)sizeof(int32_t));
        uintptr_t src_end = src_start + bytes;

        if (dst_start > src_start && dst_start < src_end) {
            for (int i = 0; i < n1; ++i) tmp2[i] = cards[p - 1 + i];
        } else {
            for (int i = 0; i < n1; ) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(n1 - i));
                vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
                __riscv_vse32_v_i32m8(dst + i, v, vl);
                i += (int)vl;
            }
        }
    }

    int n2 = c;
    if (n2 > 0) {
        int32_t *dst = (int32_t *)cards;
        const int32_t *src = (const int32_t *)tmp2;

        uintptr_t dst_start = (uintptr_t)dst;
        uintptr_t src_start = (uintptr_t)src;
        uintptr_t bytes = (uintptr_t)((unsigned)n2 * (unsigned)sizeof(int32_t));
        uintptr_t src_end = src_start + bytes;

        if (dst_start > src_start && dst_start < src_end) {
            for (int i = 0; i < n2; ++i) cards[i] = tmp2[i];
        } else {
            for (int i = 0; i < n2; ) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(n2 - i));
                vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
                __riscv_vse32_v_i32m8(dst + i, v, vl);
                i += (int)vl;
            }
        }
    }

    int n3 = p - 1;
    if (n3 > 0) {
        int32_t *dst = (int32_t *)(cards + c);
        const int32_t *src = (const int32_t *)tmp;

        uintptr_t dst_start = (uintptr_t)dst;
        uintptr_t src_start = (uintptr_t)src;
        uintptr_t bytes = (uintptr_t)((unsigned)n3 * (unsigned)sizeof(int32_t));
        uintptr_t src_end = src_start + bytes;

        if (dst_start > src_start && dst_start < src_end) {
            for (int i = 0; i < n3; ++i) cards[i + c] = tmp[i];
        } else {
            for (int i = 0; i < n3; ) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(n3 - i));
                vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
                __riscv_vse32_v_i32m8(dst + i, v, vl);
                i += (int)vl;
            }
        }
    }
}
