/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6589
 * Dataset record id: teacher::codenet_1ab22a8ef16d74d9_variant_a::typed_lane_retry_v1
 * sample_id: codenet_1ab22a8ef16d74d9_variant_a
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
int count_digit_sum_combinations(int pick_count, int target_sum, int least_digit, int *workspace, int workspace_len) {
    if (workspace == 0 || pick_count <= 0 || target_sum < 0 || least_digit < 0 || least_digit > 9) {
        return 0;
    }

    int rows = pick_count + 1;
    int cols = target_sum + 1;
    long long need = (long long)rows * (long long)cols;
    if (need > (long long)workspace_len) {
        return 0;
    }

    for (int i = 0; i < (int)need; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int digit = least_digit; digit < 10; ++digit) {
        for (int used = pick_count; used >= 1; --used) {
            int cur_base = used * cols;
            int prev_base = (used - 1) * cols;
            for (int sum = target_sum; sum >= digit; --sum) {
                int add = workspace[prev_base + (sum - digit)];
                if (add != 0) {
                    workspace[cur_base + sum] += add;
                }
            }
        }
    }

    return workspace[pick_count * cols + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_sum_combinations(int pick_count, int target_sum, int least_digit, int *workspace, int workspace_len)
{
    if (workspace == 0 || pick_count <= 0 || target_sum < 0 || least_digit < 0 || least_digit > 9) {
        return 0;
    }

    int rows = pick_count + 1;
    int cols = target_sum + 1;
    long long need = (long long)rows * (long long)cols;
    if (need > (long long)workspace_len) {
        return 0;
    }

    int total = (int)need;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vzero, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int digit = least_digit; digit < 10; ++digit) {
        for (int used = pick_count; used >= 1; --used) {
            int *__restrict cur = workspace + used * cols;
            const int *__restrict prev = workspace + (used - 1) * cols;
            int span = target_sum - digit + 1;
            int *cur_d = cur + digit;
            for (int off = 0; off < span; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur_d + off, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(prev + off, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vadd, vl);
                __riscv_vse32_v_i32m1(cur_d + off, vsum, vl);
                off += (int)vl;
            }
        }
    }

    return workspace[pick_count * cols + target_sum];
}
