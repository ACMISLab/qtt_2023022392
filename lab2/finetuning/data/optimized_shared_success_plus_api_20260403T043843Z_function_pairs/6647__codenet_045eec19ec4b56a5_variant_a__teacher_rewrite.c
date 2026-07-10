/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6647
 * Dataset record id: teacher::codenet_045eec19ec4b56a5_variant_a::signature_locked_retry_v1
 * sample_id: codenet_045eec19ec4b56a5_variant_a
 * split: val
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
int count_k_sum_stride(const int *data, int n, int stride, int k, int target, int *dp_buffer) {
    if (data == 0 || dp_buffer == 0 || n < 0 || stride <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int cells = (k + 1) * width;
    for (int i = 0; i < cells; ++i) {
        dp_buffer[i] = 0;
    }
    dp_buffer[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if (v < 0 || v > target) {
            continue;
        }
        for (int used = k; used >= 1; --used) {
            int *curr = dp_buffer + used * width;
            int *prev = dp_buffer + (used - 1) * width;
            for (int sum = target; sum >= v; --sum) {
                int ways = prev[sum - v];
                if (ways > 0) {
                    curr[sum] += ways;
                }
            }
        }
    }

    return dp_buffer[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_k_sum_stride(const int *data, int n, int stride, int k, int target, int *dp_buffer)
{
    if (data == 0 || dp_buffer == 0 || n < 0 || stride <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int cells = (k + 1) * width;

    for (int i = 0; i < cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp_buffer + i, zeros, vl);
        i += (int)vl;
    }
    dp_buffer[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if (v < 0 || v > target) {
            continue;
        }

        for (int used = k; used >= 1; --used) {
            int *curr = dp_buffer + used * width;
            int *prev = dp_buffer + (used - 1) * width;

            int sum = target;
            while (sum >= v) {
                int remaining = sum - v + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                int start = sum - (int)vl + 1;

                vint32m1_t vways = __riscv_vle32_v_i32m1(prev + (start - v), vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vways, 0, vl);

                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + start, vl);
                vint32m1_t vnext = __riscv_vadd_vv_i32m1_m(mpos, vcurr, vways, vl);
                __riscv_vse32_v_i32m1(curr + start, vnext, vl);

                sum = start - 1;
            }
        }
    }

    return dp_buffer[k * width + target];
}
