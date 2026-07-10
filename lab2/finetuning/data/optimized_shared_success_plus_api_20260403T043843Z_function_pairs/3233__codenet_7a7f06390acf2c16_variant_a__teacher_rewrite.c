/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3233
 * Dataset record id: teacher::codenet_7a7f06390acf2c16_variant_a::grounded_direct_v1
 * sample_id: codenet_7a7f06390acf2c16_variant_a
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
int count_strided_k_sum(const int *values, int n, int stride, int k, int target, int *dp) {
    if (!values || !dp || n <= 0 || stride <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int cells = (k + 1) * width;
    for (int i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int idx = 0; idx < n; ++idx) {
        int v = values[idx * stride];
        if (v < 0 || v > target) {
            continue;
        }

        for (int len = k; len >= 1; --len) {
            int base_cur = len * width;
            int base_prev = (len - 1) * width;
            for (int s = target; s >= v; --s) {
                int add = dp[base_prev + (s - v)];
                if (add != 0) {
                    dp[base_cur + s] += add;
                }
            }
        }
    }

    return dp[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *values, int n, int stride, int k, int target, int *dp)
{
    if (!values || !dp || n <= 0 || stride <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int cells = (k + 1) * width;
    {
        int i = 0;
        while (i < cells) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + i), vzero, vl);
            i += (int)vl;
        }
    }
    dp[0] = 1;

    for (int idx = 0; idx < n; ++idx) {
        int v = values[idx * stride];
        if (v < 0 || v > target) {
            continue;
        }

        int span = target - v + 1;
        for (int len = k; len >= 1; --len) {
            int base_cur = len * width;
            int base_prev = (len - 1) * width;

            int i = 0;
            while (i < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - i));
                const int *src_ptr = dp + base_prev + i;
                int *dst_ptr = dp + base_cur + v + i;

                vint32m1_t vaddend = __riscv_vle32_v_i32m1(src_ptr, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1(dst_ptr, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vcur, vaddend, vl);
                __riscv_vse32_v_i32m1(dst_ptr, vout, vl);

                i += (int)vl;
            }
        }
    }

    return dp[k * width + target];
}
