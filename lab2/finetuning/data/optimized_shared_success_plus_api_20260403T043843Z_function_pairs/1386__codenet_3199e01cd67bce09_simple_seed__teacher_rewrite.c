/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1386
 * Dataset record id: teacher::codenet_3199e01cd67bce09_simple_seed::grounded_direct_v1
 * sample_id: codenet_3199e01cd67bce09_simple_seed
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
void simple_seed_transform(const char *restrict str, char *restrict res, int n, int pos, int check) {
    for (int i = 0; i <= pos; ++i) {
        res[i] = str[pos - i];
    }

    if (check == 0) {
        for (int i = pos + 1; i < n; ++i) {
            res[i] = str[i];
        }
    } else if (check == 1 || check == 2) {
        for (int i = pos + 1; i < n; ++i) {
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_transform(const char *restrict str, char *restrict res, int n, int pos, int check)
{
    for (int i = 0; i <= pos; ++i) {
        res[i] = str[pos - i];
    }

    if (check == 0) {
        int i = pos + 1;
        if (i < 0) {
            i = 0;
        }

        const uint8_t *ps = (const uint8_t *)str + i;
        uint8_t *pd = (uint8_t *)res + i;
        for (int remaining = n - i; remaining > 0; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
            vuint8m1_t v = __riscv_vle8_v_u8m1(ps, vl);
            __riscv_vse8_v_u8m1(pd, v, vl);
            ps += vl;
            pd += vl;
            remaining -= (int)vl;
        }
    } else if (check == 1 || check == 2) {
        for (int i = pos + 1; i < n; ++i) {
        }
    }
}
