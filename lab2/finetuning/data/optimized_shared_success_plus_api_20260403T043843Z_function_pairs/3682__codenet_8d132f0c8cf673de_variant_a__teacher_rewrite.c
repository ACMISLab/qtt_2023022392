/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3682
 * Dataset record id: teacher::codenet_8d132f0c8cf673de_variant_a::grounded_direct_v1
 * sample_id: codenet_8d132f0c8cf673de_variant_a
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
int count_strided_combinations(const int *values, int length, int stride, int target, int max_pick, int *workspace) {
    if (values == 0 || workspace == 0 || length <= 0 || target < 0 || max_pick <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int cols = target + 1;
    for (int k = 0; k <= max_pick; ++k) {
        int *row = workspace + k * cols;
        for (int s = 0; s <= target; ++s) {
            row[s] = 0;
        }
    }
    workspace[0] = 1;

    int seen = 0;
    for (int i = 0; i < length; i += stride) {
        int v = *(values + i);
        ++seen;
        if (v < 0 || v > target) {
            continue;
        }

        int upper_pick = seen < max_pick ? seen : max_pick;
        for (int k = upper_pick; k >= 1; --k) {
            int *curr = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;
            for (int s = target; s >= v; --s) {
                int add = prev[s - v];
                if (add > 0) {
                    int old = curr[s];
                    if (old > 2147483647 - add) {
                        curr[s] = 2147483647;
                    } else {
                        curr[s] = old + add;
                    }
                }
            }
        }
    }

    int total = 0;
    for (int k = 1; k <= max_pick; ++k) {
        int ways = *(workspace + k * cols + target);
        if (ways > 0) {
            if (total > 2147483647 - ways) {
                return 2147483647;
            }
            total += ways;
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_combinations(const int *values, int length, int stride, int target, int max_pick, int *workspace)
{
    if (values == 0 || workspace == 0 || length <= 0 || target < 0 || max_pick <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int cols = target + 1;
    for (int k = 0; k <= max_pick; ++k) {
        int *row = workspace + k * cols;
        int s = 0;
        while (s <= target) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + s, vz, vl);
            s += (int)vl;
        }
    }
    workspace[0] = 1;

    int seen = 0;
    for (int i = 0; i < length; i += stride) {
        int v = *(values + i);
        ++seen;
        if (v < 0 || v > target) {
            continue;
        }

        int upper_pick = seen < max_pick ? seen : max_pick;
        for (int k = upper_pick; k >= 1; --k) {
            int *curr = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;

            int s = v;
            while (s <= target) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s + 1));
                vuint32m1_t vprev = __riscv_vle32_v_u32m1((const unsigned int *)(prev + (s - v)), vl);
                vuint32m1_t vcurr = __riscv_vle32_v_u32m1((const unsigned int *)(curr + s), vl);
                vuint32m1_t vsum = __riscv_vadd_vv_u32m1(vcurr, vprev, vl);
                vuint32m1_t vout = __riscv_vminu_vx_u32m1(vsum, 2147483647u, vl);
                __riscv_vse32_v_u32m1((unsigned int *)(curr + s), vout, vl);
                s += (int)vl;
            }
        }
    }

    int total = 0;
    for (int k = 1; k <= max_pick; ++k) {
        int ways = *(workspace + k * cols + target);
        if (ways > 0) {
            if (total > 2147483647 - ways) {
                return 2147483647;
            }
            total += ways;
        }
    }
    return total;
}
