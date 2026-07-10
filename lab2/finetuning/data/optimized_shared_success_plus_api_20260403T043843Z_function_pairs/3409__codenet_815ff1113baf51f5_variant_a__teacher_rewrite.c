/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3409
 * Dataset record id: teacher::codenet_815ff1113baf51f5_variant_a::grounded_direct_v1
 * sample_id: codenet_815ff1113baf51f5_variant_a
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
int count_increasing_digit_sums(int target, int max_terms, int start_digit, int *state, int state_len) {
    if (state == 0 || target < 0 || max_terms <= 0) return 0;
    if (start_digit < 1) start_digit = 1;
    if (start_digit > 9 || start_digit > target) return 0;
    if (max_terms > 9) max_terms = 9;

    int cols = target + 1;
    int rows = max_terms + 1;
    int required = rows * cols;
    if (state_len < required) return 0;

    for (int i = 0; i < required; ++i) {
        state[i] = 0;
    }
    state[0] = 1;

    for (int d = start_digit; d <= 9; ++d) {
        for (int used = max_terms - 1; used >= 0; --used) {
            int *cur = state + used * cols;
            int *nxt = cur + cols;
            for (int sum = 0; sum + d <= target; ++sum) {
                int ways = cur[sum];
                if (ways != 0) {
                    nxt[sum + d] += ways;
                }
            }
        }
    }

    int total = 0;
    for (int used = 1; used <= max_terms; ++used) {
        total += state[used * cols + target];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_sums(int target, int max_terms, int start_digit, int *state, int state_len) {
    if (state == 0 || target < 0 || max_terms <= 0) return 0;
    if (start_digit < 1) start_digit = 1;
    if (start_digit > 9 || start_digit > target) return 0;
    if (max_terms > 9) max_terms = 9;

    int cols = target + 1;
    int rows = max_terms + 1;
    int required = rows * cols;
    if (state_len < required) return 0;

    for (int i = 0; i < required; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(required - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vz, vl);
        i += (int)vl;
    }
    state[0] = 1;

    for (int d = start_digit; d <= 9; ++d) {
        int limit = target - d + 1;
        for (int used = max_terms - 1; used >= 0; --used) {
            int *cur = state + used * cols;
            int *nxt = cur + cols;
            int *nxtd = nxt + d;
            for (int sum = 0; sum < limit; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - sum));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + sum, vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(nxtd + sum, vl);
                vint32m1_t vres = __riscv_vadd_vv_i32m1(vdst, vcur, vl);
                __riscv_vse32_v_i32m1(nxtd + sum, vres, vl);
                sum += (int)vl;
            }
        }
    }

    int total = 0;
    for (int used = 1; used <= max_terms; ++used) {
        total += state[used * cols + target];
    }
    return total;
}
