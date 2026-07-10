/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0553
 * Dataset record id: teacher::codenet_12a047b10c792ec7_variant_a::grounded_direct_v1
 * sample_id: codenet_12a047b10c792ec7_variant_a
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
int count_bounded_digit_sum(const int *limits, int levels, int target, int *dp, int *tmp) {
    if (!limits || !dp || !tmp || levels <= 0 || target < 0) {
        return 0;
    }

    for (int s = 0; s <= target; ++s) {
        dp[s] = 0;
    }
    dp[0] = 1;

    for (int level = 0; level < levels; ++level) {
        int cap = limits[level];
        if (cap < 0) {
            cap = 0;
        } else if (cap > 9) {
            cap = 9;
        }

        for (int s = 0; s <= target; ++s) {
            tmp[s] = 0;
        }

        for (int s = 0; s <= target; ++s) {
            int ways = dp[s];
            if (ways == 0) {
                continue;
            }

            int max_add = target - s;
            if (cap < max_add) {
                max_add = cap;
            }

            for (int add = 0; add <= max_add; ++add) {
                tmp[s + add] += ways;
            }
        }

        for (int s = 0; s <= target; ++s) {
            dp[s] = tmp[s];
        }
    }

    return dp[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bounded_digit_sum(const int *limits, int levels, int target, int *dp, int *tmp)
{
    if (!limits || !dp || !tmp || levels <= 0 || target < 0) {
        return 0;
    }

    for (int s = 0; s <= target; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s) + 1);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + s, vz, vl);
        s += (int)vl;
    }
    dp[0] = 1;

    for (int level = 0; level < levels; ++level) {
        int cap = limits[level];
        if (cap < 0) {
            cap = 0;
        } else if (cap > 9) {
            cap = 9;
        }

        int prefix_end = cap;
        if (prefix_end > target + 1) {
            prefix_end = target + 1;
        }
        int running = 0;
        for (int s = 0; s < prefix_end; ++s) {
            running += dp[s];
            tmp[s] = running;
        }

        for (int s = cap; s <= target; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s) + 1);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int add = 0; add <= cap; ++add) {
                vint32m1_t vdp = __riscv_vle32_v_i32m1(dp + (s - add), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdp, vl);
            }

            __riscv_vse32_v_i32m1(tmp + s, vsum, vl);
            s += (int)vl;
        }

        for (int s = 0; s <= target; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s) + 1);
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(tmp + s, vl);
            __riscv_vse32_v_i32m1(dp + s, vsrc, vl);
            s += (int)vl;
        }
    }

    return dp[target];
}
