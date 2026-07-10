/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5644
 * Dataset record id: teacher::codenet_e492a31abb22fad8_simple_seed::grounded_direct_v1
 * sample_id: codenet_e492a31abb22fad8_simple_seed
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
void simple_seed_dp(const int *restrict p, int size, int n, int *restrict dp1, int *restrict dp2) {
    dp1[0] = 0;
    for (int i = 1; i <= size; ++i) {
        int m = p[i];
        for (int j = m; j <= n; ++j) {
            int candidate = dp1[j - m] + 1;
            dp1[j] = (dp1[j] > candidate) ? candidate : dp1[j];
        }
    }
    dp2[0] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(const int *restrict p, int size, int n, int *restrict dp1, int *restrict dp2)
{
    dp1[0] = 0;

    for (int i = 1; i <= size; ++i) {
        int m = p[i];
        for (int j = m; j <= n;) {
            int remaining = n - j + 1;
            int avl = (remaining < m) ? remaining : m;
            size_t vl = __riscv_vsetvl_e32m1((size_t)avl);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + (j - m)), vl);
            vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + j), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vsrc, 1, vl);

            vint32m1_t vres = __riscv_vmin_vv_i32m1(vold, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp1 + j), vres, vl);

            j += (int)vl;
        }
    }

    dp2[0] = 0;
}
