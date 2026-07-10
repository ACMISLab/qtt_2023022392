/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7306
 * Dataset record id: teacher::codenet_c333b3cbdaef5265_simple_seed::grounded_direct_v1
 * sample_id: codenet_c333b3cbdaef5265_simple_seed
 * split: test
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
void simple_seed(int N, int SIZE, const int *restrict p, int *restrict dp2) {
    dp2[0] = 0;
    for (int i = 1; i <= SIZE; ++i) {
        int m = p[i];
        if ((m & 1) != 0) {
            for (int j = m; j <= N; ++j) {
                int cand = dp2[j - m] + 1;
                dp2[j] = (dp2[j] > cand) ? cand : dp2[j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int N, int SIZE, const int *restrict p, int *restrict dp2)
{
    int32_t *dp2_32 = (int32_t *)dp2;
    const int32_t *p32 = (const int32_t *)p;

    dp2_32[0] = 0;

    for (int i = 1; i <= SIZE; ++i) {
        int m = (int)p32[i];
        if ((m & 1) != 0) {
            for (int j = m; j <= N; ) {
                size_t remaining = (size_t)(N - j + 1);
                size_t cap = remaining < (size_t)m ? remaining : (size_t)m;
                size_t vl = __riscv_vsetvl_e32m1(cap);

                const int32_t *base_prev = dp2_32 + (j - m);
                int32_t *base_cur = dp2_32 + j;

                vint32m1_t vprev = __riscv_vle32_v_i32m1(base_prev, vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(base_cur, vl);
                vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
                __riscv_vse32_v_i32m1(base_cur, vout, vl);

                j += (int)vl;
            }
        }
    }
}
