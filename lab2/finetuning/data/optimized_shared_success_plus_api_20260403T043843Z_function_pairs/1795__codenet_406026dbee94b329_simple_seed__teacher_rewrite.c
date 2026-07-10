/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1795
 * Dataset record id: teacher::codenet_406026dbee94b329_simple_seed::grounded_direct_v1
 * sample_id: codenet_406026dbee94b329_simple_seed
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
void simple_seed(int *card, const int *temp, int p, int c) {
    for (int i = p; i < p + c; ++i) {
        card[i - p + 1] = card[i];
    }
    for (int i = c + 1; i <= c + p - 1; ++i) {
        card[i] = temp[i - c - 1];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *card, const int *temp, int p, int c)
{
    if (p <= 0) {
        for (int i = p; i < p + c; ++i) {
            card[i - p + 1] = card[i];
        }
        for (int i = c + 1; i <= c + p - 1; ++i) {
            card[i] = temp[i - c - 1];
        }
        return;
    }

    if (c > 0) {
        int j = 0;
        const int32_t *src = (const int32_t *)(card + p);
        int32_t *dst = (int32_t *)(card + 1);

        while (j < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + j, vl);
            __riscv_vse32_v_i32m1(dst + j, v, vl);
            j += (int)vl;
        }
    }

    {
        int n2 = p - 1;
        if (n2 > 0) {
            int k = 0;
            const int32_t *src2 = (const int32_t *)temp;
            int32_t *dst2 = (int32_t *)(card + (c + 1));

            while (k < n2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n2 - k));
                vint32m1_t v = __riscv_vle32_v_i32m1(src2 + k, vl);
                __riscv_vse32_v_i32m1(dst2 + k, v, vl);
                k += (int)vl;
            }
        }
    }
}
