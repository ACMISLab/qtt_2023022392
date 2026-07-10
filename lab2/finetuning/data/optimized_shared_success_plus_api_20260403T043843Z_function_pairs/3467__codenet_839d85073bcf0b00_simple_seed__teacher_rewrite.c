/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3467
 * Dataset record id: teacher::codenet_839d85073bcf0b00_simple_seed::grounded_direct_v1
 * sample_id: codenet_839d85073bcf0b00_simple_seed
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
void move_segment(int *card, int *s, int p, int c) {
    for (int i = 1; i < p; ++i) {
        s[i] = card[i];
    }
    for (int i = 1; i <= c; ++i) {
        card[i] = card[p - 1 + i];
    }
    for (int i = 1; i < p; ++i) {
        card[i + c] = s[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_segment(int *card, int *s, int p, int c)
{
    if (p > 1) {
        int n = p - 1;
        const int32_t *src = (const int32_t *)(card + 1);
        int32_t *dst = (int32_t *)(s + 1);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
            __riscv_vse32_v_i32m8(dst + i, v, vl);
            i += (int)vl;
        }
    }

    if (c > 0) {
        const int32_t *src = (const int32_t *)(card + p);
        int32_t *dst = (int32_t *)(card + 1);
        int i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
            vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
            __riscv_vse32_v_i32m8(dst + i, v, vl);
            i += (int)vl;
        }
    }

    if (p > 1) {
        int n = p - 1;
        const int32_t *src = (const int32_t *)(s + 1);
        int32_t *dst = (int32_t *)(card + c + 1);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
            __riscv_vse32_v_i32m8(dst + i, v, vl);
            i += (int)vl;
        }
    }
}
