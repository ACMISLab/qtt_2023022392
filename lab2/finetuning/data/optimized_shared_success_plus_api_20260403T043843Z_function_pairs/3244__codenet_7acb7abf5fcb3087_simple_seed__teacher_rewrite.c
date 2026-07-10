/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3244
 * Dataset record id: teacher::codenet_7acb7abf5fcb3087_simple_seed::grounded_direct_v1
 * sample_id: codenet_7acb7abf5fcb3087_simple_seed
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
void update_card_sequence(int *card, const int *s, int p, int c) {
    for (int i = 1; i <= c; ++i) {
        card[i] = card[p - 1 + i];
    }
    for (int i = 1; i < p; ++i) {
        card[i + c] = s[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_card_sequence(int *card, const int *s, int p, int c)
{
    if (c > 0) {
        if (p > 0) {
            const int32_t *src = (const int32_t *)(card + p);
            int32_t *dst = (int32_t *)(card + 1);

            int idx = 0;
            while (idx < c) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(c - idx));
                vint32m8_t v = __riscv_vle32_v_i32m8(src + idx, vl);
                __riscv_vse32_v_i32m8(dst + idx, v, vl);
                idx += (int)vl;
            }
        } else {
            for (int i = 1; i <= c; ++i) {
                card[i] = card[p - 1 + i];
            }
        }
    }

    if (p > 1) {
        int n = p - 1;
        const int32_t *src = (const int32_t *)(s + 1);
        int32_t *dst = (int32_t *)(card + c + 1);
        int idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - idx));
            vint32m8_t v = __riscv_vle32_v_i32m8(src + idx, vl);
            __riscv_vse32_v_i32m8(dst + idx, v, vl);
            idx += (int)vl;
        }
    }
}
