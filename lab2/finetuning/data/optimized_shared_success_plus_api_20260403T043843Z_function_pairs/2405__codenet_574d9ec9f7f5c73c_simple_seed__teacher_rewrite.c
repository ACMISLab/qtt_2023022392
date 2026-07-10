/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2405
 * Dataset record id: teacher::codenet_574d9ec9f7f5c73c_simple_seed::grounded_direct_v1
 * sample_id: codenet_574d9ec9f7f5c73c_simple_seed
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
void simple_seed(int n, const int *restrict data, int *restrict d1, int *restrict d2) {
    d1[0] = 0;
    d2[0] = 0;
    for (int i = 0; i < 181; ++i) {
        const int di = data[i];
        for (int j = di; j <= n; ++j) {
            const int candidate = d1[j - di] + 1;
            d1[j] = (d1[j] > candidate) ? candidate : d1[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, const int *restrict data, int *restrict d1, int *restrict d2)
{
    d1[0] = 0;
    d2[0] = 0;

    for (int i = 0; i < 181; ++i) {
        const int di = data[i];
        if (di <= 0 || di > n) {
            continue;
        }

        if (di == 1) {
            for (int j = 1; j <= n; ++j) {
                const int candidate = d1[j - 1] + 1;
                if (d1[j] > candidate) d1[j] = candidate;
            }
            continue;
        }

        int j = di;
        while (j <= n) {
            const int remaining = n - j + 1;
            int chunk = di;
            if (chunk > remaining) chunk = remaining;

            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(d1 + (j - di)), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);

            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(d1 + j), vl);
            vint32m1_t vnew = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(d1 + j), vnew, vl);

            j += (int)vl;
        }
    }
}
