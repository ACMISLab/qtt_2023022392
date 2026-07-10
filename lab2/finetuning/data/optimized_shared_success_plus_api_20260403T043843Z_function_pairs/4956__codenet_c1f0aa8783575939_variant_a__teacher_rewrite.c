/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4956
 * Dataset record id: teacher::codenet_c1f0aa8783575939_variant_a::grounded_direct_v1
 * sample_id: codenet_c1f0aa8783575939_variant_a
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
int count_increasing_digit_combinations_dp(int picks, int target, int lower, int *workspace, int workspace_len) {
    if (!workspace || picks < 0 || target < 0 || lower < 0 || lower > 9) {
        return 0;
    }

    if (picks == 0) {
        return target == 0 ? 1 : 0;
    }

    if (picks > 10 - lower) {
        return 0;
    }

    int cols = target + 1;
    long long needed = (long long)(picks + 1) * cols;
    if (needed > workspace_len) {
        return 0;
    }

    for (long long i = 0; i < needed; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int digit = lower; digit <= 9; ++digit) {
        for (int k = picks; k >= 1; --k) {
            int *cur = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;
            for (int sum = target; sum >= digit; --sum) {
                int add = prev[sum - digit];
                if (add) {
                    cur[sum] += add;
                }
            }
        }
    }

    return workspace[picks * cols + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_combinations_dp(int picks, int target, int lower, int *workspace, int workspace_len)
{
    if (!workspace || picks < 0 || target < 0 || lower < 0 || lower > 9) {
        return 0;
    }

    if (picks == 0) {
        return target == 0 ? 1 : 0;
    }

    if (picks > 10 - lower) {
        return 0;
    }

    const int cols = target + 1;
    long long needed = (long long)(picks + 1) * (long long)cols;
    if (needed > workspace_len) {
        return 0;
    }

    const int total = (int)needed;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int digit = lower; digit <= 9; ++digit) {
        for (int k = picks; k >= 1; --k) {
            int *cur = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;

            int sum = target;
            while (sum >= digit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(sum - digit + 1));
                int start = sum - (int)vl + 1;

                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + start, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(prev + (start - digit), vl);
                vint32m1_t vres = __riscv_vadd_vv_i32m1(vcur, vadd, vl);
                __riscv_vse32_v_i32m1(cur + start, vres, vl);

                sum -= (int)vl;
            }
        }
    }

    return workspace[picks * cols + target];
}
