/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4693
 * Dataset record id: teacher::codenet_b5ecb8112b62971b_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5ecb8112b62971b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int update_max_score_if_complete(const int *A, int R, int C, int cur, int max_value) {
    if (cur == R) {
        int sum = 0;
        for (int i = 0; i < C; i++) {
            int sum1 = 0, sum2 = 0;
            for (int j = 0; j < R; j++) {
                if (A[j * C + i] == 1) sum1++;
                else sum2++;
            }
            sum += (sum1 > sum2) ? sum1 : sum2;
        }
        if (sum > max_value) max_value = sum;
    }
    return max_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_max_score_if_complete(const int *A, int R, int C, int cur, int max_value)
{
    if (cur == R) {
        int sum = 0;
        if (C > 0 && R > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)C);
            const int block = (int)vl;
            const int full_cols = C - (C % block);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsum = vzero;

            int i = 0;
            for (; i < full_cols; i += block) {
                vint32m1_t vcnt = vzero;
                for (int j = 0; j < R; ++j) {
                    const int32_t *rowp =
                        (const int32_t *)(A + (size_t)j * (size_t)C + (size_t)i);
                    vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                    vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                    vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
                }

                vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcnt, R, vl);
                vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
            sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

            for (; i < C; ++i) {
                int sum1 = 0, sum2 = 0;
                for (int j = 0; j < R; ++j) {
                    if (A[j * C + i] == 1)
                        sum1++;
                    else
                        sum2++;
                }
                sum += (sum1 > sum2) ? sum1 : sum2;
            }
        }

        if (sum > max_value) max_value = sum;
    }
    return max_value;
}
