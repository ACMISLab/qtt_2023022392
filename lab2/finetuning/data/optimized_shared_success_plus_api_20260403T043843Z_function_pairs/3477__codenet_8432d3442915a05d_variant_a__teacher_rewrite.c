/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3477
 * Dataset record id: teacher::codenet_8432d3442915a05d_variant_a::grounded_direct_v1
 * sample_id: codenet_8432d3442915a05d_variant_a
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
int count_strict_digit_sum_ways(int n, int s, int b, int *state, int state_len)
{
    if (state == 0 || n <= 0 || s < 0 || b < 0 || b > 9) return 0;
    if (n > 10 - b) return 0;

    int stride = s + 1;
    int required = (n + 1) * stride;
    if (state_len < required) return 0;

    for (int i = 0; i < required; ++i) state[i] = 0;
    state[0] = 1;

    for (int digit = b; digit <= 9; ++digit) {
        for (int used = n - 1; used >= 0; --used) {
            int src = used * stride;
            int dst = (used + 1) * stride;
            for (int sum = 0; sum + digit <= s; ++sum) {
                int ways = state[src + sum];
                if (ways > 0) {
                    state[dst + sum + digit] += ways;
                }
            }
        }
    }

    return state[n * stride + s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_sum_ways(int n, int s, int b, int *state, int state_len)
{
    if (state == 0 || n <= 0 || s < 0 || b < 0 || b > 9) return 0;
    if (n > 10 - b) return 0;

    int stride = s + 1;
    int required = (n + 1) * stride;
    if (state_len < required) return 0;

    int i = 0;
    while (i < required) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(required - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vz, vl);
        i += (int)vl;
    }
    state[0] = 1;

    for (int digit = b; digit <= 9; ++digit) {
        int limit = s - digit;
        if (limit < 0) continue;

        for (int used = n - 1; used >= 0; --used) {
            int src = used * stride;
            int dst = (used + 1) * stride;

            int sum = 0;
            while (sum <= limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - sum + 1));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(state + src + sum, vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vsrc, 0, vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(state + dst + sum + digit, vl);
                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1_m(mpos, state + dst + sum + digit, vnew, vl);
                sum += (int)vl;
            }
        }
    }

    return state[n * stride + s];
}
