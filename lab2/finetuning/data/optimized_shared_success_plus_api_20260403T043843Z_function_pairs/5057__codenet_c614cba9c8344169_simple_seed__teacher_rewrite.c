/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5057
 * Dataset record id: teacher::codenet_c614cba9c8344169_simple_seed::grounded_direct_v1
 * sample_id: codenet_c614cba9c8344169_simple_seed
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
void simple_seed(int *restrict dp1, const int *restrict p, int size, int n) {
    dp1[0] = 0;
    for (int i = 1; i <= size; ++i) {
        int m = p[i];
        for (int j = m; j <= n; ++j) {
            int cand = dp1[j - m] + 1;
            dp1[j] = (dp1[j] > cand) ? cand : dp1[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict dp1, const int *restrict p, int size, int n)
{
    dp1[0] = 0;

    for (int i = 1; i <= size; ++i) {
        int m = p[i];

        if (m <= 0) {
            for (int j = m; j <= n; ++j) {
                int cand = dp1[j - m] + 1;
                dp1[j] = (dp1[j] > cand) ? cand : dp1[j];
            }
            continue;
        }

        int32_t *dp = (int32_t *)dp1;
        for (int j = m; j <= n; ) {
            size_t remaining = (size_t)(n - j + 1);
            size_t avl = remaining < (size_t)m ? remaining : (size_t)m;
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vprev = __riscv_vle32_v_i32m1(dp + (j - m), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1(dp + j, vl);
            vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);

            __riscv_vse32_v_i32m1(dp + j, vout, vl);
            j += (int)vl;
        }
    }
}
