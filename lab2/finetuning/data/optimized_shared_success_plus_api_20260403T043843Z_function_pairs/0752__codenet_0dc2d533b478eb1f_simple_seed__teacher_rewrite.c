/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0752
 * Dataset record id: teacher::codenet_0dc2d533b478eb1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_0dc2d533b478eb1f_simple_seed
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
void simple_seed(int *card, int *buf, int p, int c) {
    for (int i = 0; i < c; ++i) {
        buf[i] = card[p + i];
    }
    for (int i = p - 1; i >= 0; --i) {
        card[c + i] = card[i];
    }
    for (int i = 0; i < c; ++i) {
        card[i] = buf[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *card, int *buf, int p, int c)
{
    int32_t *card32 = (int32_t *)card;
    int32_t *buf32 = (int32_t *)buf;

    int i = 0;
    while (i < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(card32 + p + i, vl);
        __riscv_vse32_v_i32m1(buf32 + i, v, vl);
        i += (int)vl;
    }

    if (p > 0) {
        if (c >= 0) {
            size_t remaining = (size_t)p;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                size_t start = remaining - vl;
                vint32m1_t v = __riscv_vle32_v_i32m1(card32 + (int)start, vl);
                __riscv_vse32_v_i32m1(card32 + c + (int)start, v, vl);
                remaining = start;
            }
        } else {
            for (int i = p - 1; i >= 0; --i) {
                card[c + i] = card[i];
            }
        }
    }

    i = 0;
    while (i < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(buf32 + i, vl);
        __riscv_vse32_v_i32m1(card32 + i, v, vl);
        i += (int)vl;
    }
}
