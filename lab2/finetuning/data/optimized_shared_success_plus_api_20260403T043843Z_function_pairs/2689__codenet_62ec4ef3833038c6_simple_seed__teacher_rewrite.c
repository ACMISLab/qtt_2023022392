/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2689
 * Dataset record id: teacher::codenet_62ec4ef3833038c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_62ec4ef3833038c6_simple_seed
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
void card_prepend(int *card, const int *buf, int p, int c) {
    for (int i = p - 1; i >= 0; --i) {
        card[c + i] = card[i];
    }
    for (int i = 0; i < c; ++i) {
        card[i] = buf[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void card_prepend(int *card, const int *buf, int p, int c)
{
    int i = p;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)i);
        int start = i - (int)vl;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + start), vl);
        __riscv_vse32_v_i32m1((int32_t *)(card + c + start), v, vl);
        i = start;
    }

    int j = 0;
    while (j < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(buf + j), vl);
        __riscv_vse32_v_i32m1((int32_t *)(card + j), v, vl);
        j += (int)vl;
    }
}
