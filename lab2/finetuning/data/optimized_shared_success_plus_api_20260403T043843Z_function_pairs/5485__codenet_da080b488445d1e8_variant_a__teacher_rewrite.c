/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5485
 * Dataset record id: teacher::codenet_da080b488445d1e8_variant_a::grounded_direct_v1
 * sample_id: codenet_da080b488445d1e8_variant_a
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
int count_digit_descent_paths(int sum, int depth_limit, int *state, int *buffer, int capacity) {
    if (sum < 0 || depth_limit <= 0 || state == 0 || buffer == 0 || capacity <= sum) {
        return 0;
    }

    for (int r = 0; r <= sum; ++r) {
        state[r] = 0;
    }
    state[sum] = 1;

    for (int depth = 0; depth < depth_limit; ++depth) {
        for (int r = 0; r <= sum; ++r) {
            buffer[r] = 0;
        }

        for (int r = 0; r <= sum; ++r) {
            int ways = state[r];
            if (ways == 0) {
                continue;
            }
            for (int d = 0; d < 10 && d <= r; ++d) {
                buffer[r - d] += ways;
            }
        }

        for (int r = 0; r <= sum; ++r) {
            state[r] = buffer[r];
        }
    }

    int total = 0;
    for (int r = 0; r <= sum; ++r) {
        total += state[r];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_descent_paths(int sum, int depth_limit, int *state, int *buffer, int capacity)
{
    if (sum < 0 || depth_limit <= 0 || state == 0 || buffer == 0 || capacity <= sum) {
        return 0;
    }

    int n = sum + 1;
    int max_d = (sum < 9) ? sum : 9;
    int limit_full = n - max_d;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vzero, vl);
        i += (int)vl;
    }
    state[sum] = 1;

    for (int depth = 0; depth < depth_limit; ++depth) {
        int i = 0;
        for (; i < limit_full; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit_full - i));
            vint32m1_t vout = __riscv_vle32_v_i32m1(state + i, vl);
            for (int d = 1; d <= max_d; ++d) {
                vint32m1_t vs = __riscv_vle32_v_i32m1(state + i + d, vl);
                vout = __riscv_vadd_vv_i32m1(vout, vs, vl);
            }
            __riscv_vse32_v_i32m1(buffer + i, vout, vl);
            i += (int)vl;
        }
        for (; i < n; ++i) {
            int acc = 0;
            int end = i + max_d;
            if (end >= n) {
                end = n - 1;
            }
            for (int j = i; j <= end; ++j) {
                acc += state[j];
            }
            buffer[i] = acc;
        }

        for (i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vb = __riscv_vle32_v_i32m1(buffer + i, vl);
            __riscv_vse32_v_i32m1(state + i, vb, vl);
            i += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs = __riscv_vle32_v_i32m1(state + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total_tmp[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(total_tmp, vred, vl1);
    return total_tmp[0];
}
