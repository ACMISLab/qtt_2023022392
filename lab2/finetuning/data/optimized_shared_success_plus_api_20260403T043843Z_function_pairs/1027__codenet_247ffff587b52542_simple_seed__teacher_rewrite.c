/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1027
 * Dataset record id: teacher::codenet_247ffff587b52542_simple_seed::grounded_direct_v1
 * sample_id: codenet_247ffff587b52542_simple_seed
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
void rearrange_cards(int *card, int *temp, int p, int c) {
    for (int i = 0; i < p - 1; i++) {
        temp[i] = card[i + 1];
    }
    for (int i = p; i < p + c; i++) {
        card[i - p + 1] = card[i];
    }
    for (int i = c + 1; i <= c + p - 1; i++) {
        card[i] = temp[i - c - 1];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rearrange_cards(int *card, int *temp, int p, int c)
{
    int n1 = p - 1;

    if (c == 0) {
        return;
    }

    if (n1 > 0) {
        int i = 0;
        while (i < n1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + 1 + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(temp + i), v, vl);
            i += (int)vl;
        }
    }

    if (c > 0) {
        int i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + p + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card + 1 + i), v, vl);
            i += (int)vl;
        }
    }

    if (n1 > 0) {
        int i = 0;
        while (i < n1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temp + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card + (c + 1) + i), v, vl);
            i += (int)vl;
        }
    }
}
