/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2914
 * Dataset record id: teacher::codenet_6b9e5f80da55ba29_simple_seed::grounded_direct_v1
 * sample_id: codenet_6b9e5f80da55ba29_simple_seed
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
void rotate_cards_segment(int n, int c, int p, int *cards, int *tmp) {
    int i;
    for (i = 1; i <= n; ++i) {
        tmp[i] = cards[i];
    }
    for (i = 0; i < c; ++i) {
        cards[i + 1] = tmp[p + i];
    }
    for (i = 1; i < p; ++i) {
        cards[c + i] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_cards_segment(int n, int c, int p, int *cards, int *tmp)
{
    if (n > 0) {
        const int32_t *src = (const int32_t *)(cards + 1);
        int32_t *dst = (int32_t *)(tmp + 1);
        size_t remaining = (size_t)n;
        size_t offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + offset, vl);
            __riscv_vse32_v_i32m1(dst + offset, v, vl);
            offset += vl;
            remaining -= vl;
        }
    }

    if (c > 0) {
        const int32_t *src = (const int32_t *)(tmp + p);
        int32_t *dst = (int32_t *)(cards + 1);
        size_t remaining = (size_t)c;
        size_t offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + offset, vl);
            __riscv_vse32_v_i32m1(dst + offset, v, vl);
            offset += vl;
            remaining -= vl;
        }
    }

    const int count3 = p - 1;
    if (count3 > 0) {
        const int32_t *src = (const int32_t *)(tmp + 1);
        int32_t *dst = (int32_t *)(cards + c + 1);
        size_t remaining = (size_t)count3;
        size_t offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + offset, vl);
            __riscv_vse32_v_i32m1(dst + offset, v, vl);
            offset += vl;
            remaining -= vl;
        }
    }
}
