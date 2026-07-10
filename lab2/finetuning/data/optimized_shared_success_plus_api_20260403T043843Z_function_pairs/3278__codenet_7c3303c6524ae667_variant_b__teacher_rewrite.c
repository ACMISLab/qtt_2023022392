/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3278
 * Dataset record id: teacher::codenet_7c3303c6524ae667_variant_b::grounded_direct_v1
 * sample_id: codenet_7c3303c6524ae667_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int count_increasing_digit_sum_paths(int length, int target_sum, int final_state[10][46]) {
    int prev[10][46];
    int next[10][46];
    int d, s, step;
    int total = 0;

    for (d = 0; d < 10; ++d) {
        for (s = 0; s <= 45; ++s) {
            prev[d][s] = 0;
            next[d][s] = 0;
            final_state[d][s] = 0;
        }
    }

    if (length <= 0 || length > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    for (d = 0; d <= 9; ++d) {
        if (d <= target_sum) {
            prev[d][d] = 1;
        }
    }

    for (step = 2; step <= length; ++step) {
        for (d = 0; d < 10; ++d) {
            for (s = 0; s <= target_sum; ++s) {
                next[d][s] = 0;
            }
        }

        for (d = 0; d < 10; ++d) {
            for (s = 0; s <= target_sum; ++s) {
                int ways = prev[d][s];
                int nd;
                if (ways == 0) {
                    continue;
                }
                for (nd = d + 1; nd <= 9; ++nd) {
                    int ns = s + nd;
                    if (ns > target_sum) {
                        break;
                    }
                    next[nd][ns] += ways;
                }
            }
        }

        for (d = 0; d < 10; ++d) {
            for (s = 0; s <= target_sum; ++s) {
                prev[d][s] = next[d][s];
            }
        }
    }

    for (d = 0; d < 10; ++d) {
        for (s = 0; s <= target_sum; ++s) {
            final_state[d][s] = prev[d][s];
        }
        total += prev[d][target_sum];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_sum_paths(int length, int target_sum, int final_state[10][46])
{
    int prev[10][46];
    int next[10][46];
    int total = 0;

    for (int d = 0; d < 10; ++d) {
        for (int col = 0; col < 46;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(46 - col));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&prev[d][col], vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)&next[d][col], vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)&final_state[d][col], vz, vl);
            col += (int)vl;
        }
    }

    if (length <= 0 || length > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    for (int d = 0; d <= 9; ++d) {
        if (d <= target_sum) {
            prev[d][d] = 1;
        }
    }

    int limit = target_sum + 1;

    for (int step = 2; step <= length; ++step) {
        for (int d = 0; d < 10; ++d) {
            for (int col = 0; col < limit;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - col));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)&next[d][col], vz, vl);
                col += (int)vl;
            }
        }

        for (int nd = 0; nd < 10; ++nd) {
            for (int d = 0; d < nd; ++d) {
                for (int ns = nd; ns < limit;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - ns));
                    vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)&next[nd][ns], vl);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&prev[d][ns - nd], vl);
                    vdst = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&next[nd][ns], vdst, vl);
                    ns += (int)vl;
                }
            }
        }

        for (int d = 0; d < 10; ++d) {
            for (int col = 0; col < limit;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - col));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&next[d][col], vl);
                __riscv_vse32_v_i32m1((int32_t *)&prev[d][col], v, vl);
                col += (int)vl;
            }
        }
    }

    for (int d = 0; d < 10; ++d) {
        for (int col = 0; col < limit;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - col));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&prev[d][col], vl);
            __riscv_vse32_v_i32m1((int32_t *)&final_state[d][col], v, vl);
            col += (int)vl;
        }
        total += prev[d][target_sum];
    }

    return total;
}
