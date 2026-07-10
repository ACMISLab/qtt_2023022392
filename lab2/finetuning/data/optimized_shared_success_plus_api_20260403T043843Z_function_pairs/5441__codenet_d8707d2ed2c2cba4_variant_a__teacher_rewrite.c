/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5441
 * Dataset record id: teacher::codenet_d8707d2ed2c2cba4_variant_a::grounded_direct_v1
 * sample_id: codenet_d8707d2ed2c2cba4_variant_a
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
int count_digit_combinations_sum(int n, int s, int start_digit, int *workspace, int workspace_len) {
    if (n < 0 || s < 0 || start_digit < 0 || start_digit > 9 || workspace == 0 || workspace_len <= 0) {
        return -1;
    }
    if (n == 0 && s == 0) {
        return 1;
    }
    if (n == 0 || n > (10 - start_digit)) {
        return 0;
    }

    long long cols_ll = (long long)s + 1;
    long long need_ll = (long long)(n + 1) * cols_ll;
    if (need_ll > (long long)workspace_len) {
        return -1;
    }

    int cols = (int)cols_ll;
    int need = (int)need_ll;
    for (int i = 0; i < need; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int digit = start_digit; digit <= 9; ++digit) {
        for (int used = n; used >= 1; --used) {
            int *curr = workspace + used * cols;
            int *prev = workspace + (used - 1) * cols;
            for (int sum = s; sum >= digit; --sum) {
                if (prev[sum - digit] != 0) {
                    curr[sum] += prev[sum - digit];
                }
            }
        }
    }

    return workspace[n * cols + s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_combinations_sum(int n, int s, int start_digit, int *workspace, int workspace_len)
{
    if (n < 0 || s < 0 || start_digit < 0 || start_digit > 9 || workspace == 0 || workspace_len <= 0) {
        return -1;
    }
    if (n == 0 && s == 0) {
        return 1;
    }
    if (n == 0 || n > (10 - start_digit)) {
        return 0;
    }

    long long cols_ll = (long long)s + 1;
    long long need_ll = (long long)(n + 1) * cols_ll;
    if (need_ll > (long long)workspace_len) {
        return -1;
    }

    int cols = (int)cols_ll;
    int need = (int)need_ll;

    int zi = 0;
    while (zi < need) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(need - zi));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + zi, vz, vl);
        zi += (int)vl;
    }
    workspace[0] = 1;

    for (int digit = start_digit; digit <= 9; ++digit) {
        if (digit > s) {
            continue;
        }
        int span = s - digit + 1;
        for (int used = n; used >= 1; --used) {
            int *curr = workspace + used * cols;
            const int *prev = workspace + (used - 1) * cols;
            int *curr_digit = curr + digit;

            int offset = 0;
            while (offset < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - offset));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr_digit + offset, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + offset, vl);
                vcurr = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                __riscv_vse32_v_i32m1(curr_digit + offset, vcurr, vl);
                offset += (int)vl;
            }
        }
    }

    return workspace[n * cols + s];
}
