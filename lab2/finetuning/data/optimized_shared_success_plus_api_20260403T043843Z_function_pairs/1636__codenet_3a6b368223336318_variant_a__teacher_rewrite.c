/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1636
 * Dataset record id: teacher::codenet_3a6b368223336318_variant_a::grounded_direct_v1
 * sample_id: codenet_3a6b368223336318_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_distinct_sum_ways(int max_value, int picks, int target, int *dp, int dp_len) {
    if (dp == 0 || max_value <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int need = (picks + 1) * width;
    if (dp_len < need) {
        return 0;
    }

    for (int i = 0; i < need; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int v = 1; v <= max_value; ++v) {
        int upper_k = picks < v ? picks : v;
        for (int k = upper_k; k >= 1; --k) {
            int base_cur = k * width;
            int base_prev = (k - 1) * width;
            for (int s = target; s >= v; --s) {
                int ways = dp[base_prev + (s - v)];
                if (ways != 0) {
                    dp[base_cur + s] += ways;
                }
            }
        }
    }

    return dp[picks * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_distinct_sum_ways(int max_value, int picks, int target, int *dp, int dp_len)
{
    if (dp == 0 || max_value <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int need = (picks + 1) * width;
    if (dp_len < need) {
        return 0;
    }

    int32_t *dp32 = (int32_t *)(void *)dp;

    for (int i = 0; i < need; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(need - i));
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4(dp32 + i, vz, vl);
        i += (int)vl;
    }
    dp32[0] = 1;

    for (int v = 1; v <= max_value; ++v) {
        int upper_k = picks < v ? picks : v;
        for (int k = upper_k; k >= 1; --k) {
            int limit = target - v;
            if (limit < 0) {
                continue;
            }

            int base_cur = k * width;
            int base_prev = (k - 1) * width;
            int base_cur_v = base_cur + v;

            for (int off = 0; off <= limit; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(limit - off + 1));
                const int32_t *prevp = dp32 + base_prev + off;
                int32_t *curp = dp32 + base_cur_v + off;

                vint32m4_t vprev = __riscv_vle32_v_i32m4(prevp, vl);
                vint32m4_t vcur = __riscv_vle32_v_i32m4(curp, vl);
                vint32m4_t vnew = __riscv_vadd_vv_i32m4(vcur, vprev, vl);
                __riscv_vse32_v_i32m4(curp, vnew, vl);

                off += (int)vl;
            }
        }
    }

    return (int)dp32[picks * width + target];
}
