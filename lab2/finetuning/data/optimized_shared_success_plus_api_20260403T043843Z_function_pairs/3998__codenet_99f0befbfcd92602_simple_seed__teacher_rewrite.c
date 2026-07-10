/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3998
 * Dataset record id: teacher::codenet_99f0befbfcd92602_simple_seed::grounded_direct_v1
 * sample_id: codenet_99f0befbfcd92602_simple_seed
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
void init(int *dp, int max_p, int max_c) {
    for (int i = 0; i < max_p; ++i) {
        for (int j = 1; j <= max_c; ++j) {
            dp[i * (max_c + 1) + j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *dp, int max_p, int max_c)
{
    if (max_p <= 0 || max_c <= 0) {
        return;
    }

    int stride = max_c + 1;
    for (int i = 0; i < max_p; ++i) {
        int32_t *row = (int32_t *)dp + (ptrdiff_t)i * (ptrdiff_t)stride + 1;
        int remaining = max_c;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row, vz, vl);
            row += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }
}
