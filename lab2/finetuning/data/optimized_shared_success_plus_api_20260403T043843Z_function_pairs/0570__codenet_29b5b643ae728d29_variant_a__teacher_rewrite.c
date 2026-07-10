/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0570
 * Dataset record id: teacher::codenet_29b5b643ae728d29_variant_a::grounded_direct_v1
 * sample_id: codenet_29b5b643ae728d29_variant_a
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
int count_k_sum_combinations(const int *values, int len, int k, int target, int *dp_buffer) {
    if (!values || !dp_buffer || len <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int total = (k + 1) * width;
    for (int i = 0; i < total; ++i) {
        dp_buffer[i] = 0;
    }
    dp_buffer[0] = 1;

    for (int idx = 0; idx < len; ++idx) {
        int v = values[idx];
        if (v < 0 || v > target) {
            continue;
        }
        for (int used = k; used >= 1; --used) {
            int *curr = dp_buffer + used * width;
            int *prev = dp_buffer + (used - 1) * width;
            for (int sum = target; sum >= v; --sum) {
                curr[sum] += prev[sum - v];
            }
        }
    }

    return dp_buffer[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_k_sum_combinations(const int *values, int len, int k, int target, int *dp_buffer)
{
    if (!values || !dp_buffer || len <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    int total = (k + 1) * width;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));
        vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4(dp_buffer + i, vzero, vl);
        i += (int)vl;
    }
    dp_buffer[0] = 1;

    for (int idx = 0; idx < len; ++idx) {
        int v = values[idx];
        if (v < 0 || v > target) {
            continue;
        }

        int span = target - v + 1;
        for (int used = k; used >= 1; --used) {
            int *curr = dp_buffer + used * width;
            const int *prev = dp_buffer + (used - 1) * width;

            int offset = 0;
            while (offset < span) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(span - offset));
                vint32m4_t vcurr = __riscv_vle32_v_i32m4(curr + v + offset, vl);
                vint32m4_t vprev = __riscv_vle32_v_i32m4(prev + offset, vl);
                vint32m4_t vout = __riscv_vadd_vv_i32m4(vcurr, vprev, vl);
                __riscv_vse32_v_i32m4(curr + v + offset, vout, vl);
                offset += (int)vl;
            }
        }
    }

    return dp_buffer[k * width + target];
}
