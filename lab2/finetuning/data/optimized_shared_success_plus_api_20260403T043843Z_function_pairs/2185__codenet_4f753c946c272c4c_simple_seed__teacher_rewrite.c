/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2185
 * Dataset record id: teacher::codenet_4f753c946c272c4c_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f753c946c272c4c_simple_seed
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
int count_expression_ways(int n, const int *num, int ans, int dp[21][n]) {
    for (int i = 0; i < n - 1; i++) {
        for (int val = 0; val <= 20; val++) {
            if (dp[val][i] > 0) {
                int add = val + num[i + 1];
                if (0 <= add && add <= 20) {
                    dp[add][i + 1] += dp[val][i];
                }
                int sub = val - num[i + 1];
                if (0 <= sub && sub <= 20) {
                    dp[sub][i + 1] += dp[val][i];
                }
            }
        }
    }
    return dp[ans][n - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_expression_ways(int n, const int *num, int ans, int dp[21][n]) {
    for (int i = 0; i < n - 1; i++) {
        int k = num[i + 1];
        unsigned int sh = (k < 0) ? (unsigned int)(-k) : (unsigned int)k;

        if (sh > 20u) {
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int32_t);
        size_t vl = __riscv_vsetvl_e32m8(21);

        const int32_t *cur_ptr = (const int32_t *)&dp[0][i];
        int32_t *next_ptr = (int32_t *)&dp[0][i + 1];

        vint32m8_t cur = __riscv_vlse32_v_i32m8(cur_ptr, byte_stride, vl);
        vint32m8_t nextv = __riscv_vlse32_v_i32m8(next_ptr, byte_stride, vl);

        vint32m8_t zero = __riscv_vmv_v_x_i32m8(0, vl);
        vint32m8_t curpos = __riscv_vmax_vx_i32m8(cur, 0, vl);

        vint32m8_t vadd = zero;
        vint32m8_t vsub = zero;
        if (k >= 0) {
            vadd = __riscv_vslideup_vx_i32m8(zero, curpos, sh, vl);
            vsub = __riscv_vslidedown_vx_i32m8(curpos, sh, vl);
        } else {
            vadd = __riscv_vslidedown_vx_i32m8(curpos, sh, vl);
            vsub = __riscv_vslideup_vx_i32m8(zero, curpos, sh, vl);
        }

        nextv = __riscv_vadd_vv_i32m8(nextv, vadd, vl);
        nextv = __riscv_vadd_vv_i32m8(nextv, vsub, vl);
        __riscv_vsse32_v_i32m8(next_ptr, byte_stride, nextv, vl);
    }
    return dp[ans][n - 1];
}
