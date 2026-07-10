/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1112
 * Dataset record id: teacher::codenet_276d0b5521ec8948_simple_seed::grounded_direct_v1
 * sample_id: codenet_276d0b5521ec8948_simple_seed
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
void move_block_to_front(int *cards, int *temp, int p, int c) {
    for (int i = 0; i < c; i++) {
        temp[i] = cards[p + i - 1];
    }

    for (int i = p - 2; i >= 0; i--) {
        cards[i + c] = cards[i];
    }

    for (int i = 0; i < c; i++) {
        cards[i] = temp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_block_to_front(int *cards, int *temp, int p, int c)
{
    if (c > 0) {
        int i = 0;
        const int base = p - 1;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
            const int32_t *src = (const int32_t *)(cards + base + i);
            int32_t *dst = (int32_t *)(temp + i);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(dst, v, vl);
            i += (int)vl;
        }
    }

    if (p >= 2) {
        int n = p - 1;
        while (n > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)n);
            int start = n - (int)vl;
            const int32_t *src = (const int32_t *)(cards + start);
            int32_t *dst = (int32_t *)(cards + start + c);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(dst, v, vl);
            n = start;
        }
    }

    if (c > 0) {
        int i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
            const int32_t *src = (const int32_t *)(temp + i);
            int32_t *dst = (int32_t *)(cards + i);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(dst, v, vl);
            i += (int)vl;
        }
    }
}
