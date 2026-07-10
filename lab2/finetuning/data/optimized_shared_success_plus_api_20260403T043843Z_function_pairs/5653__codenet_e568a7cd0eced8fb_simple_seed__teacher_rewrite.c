/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5653
 * Dataset record id: teacher::codenet_e568a7cd0eced8fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_e568a7cd0eced8fb_simple_seed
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
void shuffle(int p, int c, int *card, int *s) {
    for (int i = 1; i < p; ++i) {
        s[i] = card[i];
    }
    for (int i = 1; i <= c; ++i) {
        card[i] = card[p - 1 + i];
    }
    for (int i = 1; i < p; ++i) {
        card[c + i] = s[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shuffle(int p, int c, int *card, int *s)
{
    if (p <= 1) {
        return;
    }

    for (int i = 1; i < p; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(s + i), v, vl);
        i += (int)vl;
    }

    for (int i = 1; i <= c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i + 1));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + (p - 1 + i)), vl);
        __riscv_vse32_v_i32m1((int32_t *)(card + i), v, vl);
        i += (int)vl;
    }

    for (int i = 1; i < p; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(card + (c + i)), v, vl);
        i += (int)vl;
    }
}
