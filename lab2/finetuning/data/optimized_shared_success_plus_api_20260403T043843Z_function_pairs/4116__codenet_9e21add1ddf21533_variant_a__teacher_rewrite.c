/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4116
 * Dataset record id: teacher::codenet_9e21add1ddf21533_variant_a::grounded_direct_v1
 * sample_id: codenet_9e21add1ddf21533_variant_a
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
int count_strict_digit_combinations(int n, int s, int begin, int *workspace, int workspace_len) {
    if (workspace == 0 || n < 0 || s < 0 || begin < 0 || begin > 9) {
        return 0;
    }

    int stride = s + 1;
    int required = (n + 1) * stride;
    if (workspace_len < required) {
        return 0;
    }

    for (int i = 0; i < required; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int digit = begin; digit <= 9; ++digit) {
        for (int k = n; k >= 1; --k) {
            int *curr = workspace + k * stride;
            int *prev = workspace + (k - 1) * stride;
            for (int sum = s; sum >= digit; --sum) {
                int ways = prev[sum - digit];
                if (ways != 0) {
                    curr[sum] += ways;
                }
            }
        }
    }

    return workspace[n * stride + s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_combinations(int n, int s, int begin, int *workspace, int workspace_len)
{
    if (workspace == 0 || n < 0 || s < 0 || begin < 0 || begin > 9) {
        return 0;
    }

    int stride = s + 1;
    int required = (n + 1) * stride;
    if (workspace_len < required) {
        return 0;
    }

    int idx = 0;
    while (idx < required) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(required - idx));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(workspace + idx), vz, vl);
        idx += (int)vl;
    }
    workspace[0] = 1;

    for (int digit = begin; digit <= 9; ++digit) {
        for (int k = n; k >= 1; --k) {
            int *curr = workspace + k * stride;
            int *prev = workspace + (k - 1) * stride;
            int sum = s;
            while (sum >= digit) {
                int remaining = sum - digit + 1;
                size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
                int start = sum - (int)vl + 1;

                vint32m8_t vcurr = __riscv_vle32_v_i32m8((const int32_t *)(curr + start), vl);
                vint32m8_t vprev = __riscv_vle32_v_i32m8((const int32_t *)(prev + start - digit), vl);
                vint32m8_t vout = __riscv_vadd_vv_i32m8(vcurr, vprev, vl);
                __riscv_vse32_v_i32m8((int32_t *)(curr + start), vout, vl);

                sum = start - 1;
            }
        }
    }

    return workspace[n * stride + s];
}
