/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3573
 * Dataset record id: teacher::codenet_89171fff58675f64_variant_b::grounded_direct_v1
 * sample_id: codenet_89171fff58675f64_variant_b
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
int count_descending_compositions(int steps, int initial_bound, int target_sum) {
    if (steps <= 0 || initial_bound <= 0 || target_sum < 0) {
        return 0;
    }

    long long curr[initial_bound + 1][target_sum + 1];
    long long next[initial_bound + 1][target_sum + 1];

    for (int b = 0; b <= initial_bound; ++b) {
        for (int s = 0; s <= target_sum; ++s) {
            curr[b][s] = 0;
            next[b][s] = 0;
        }
    }

    curr[initial_bound][0] = 1;

    for (int step = 0; step < steps; ++step) {
        for (int b = 0; b <= initial_bound; ++b) {
            for (int s = 0; s <= target_sum; ++s) {
                next[b][s] = 0;
            }
        }

        for (int b = 1; b <= initial_bound; ++b) {
            for (int s = 0; s <= target_sum; ++s) {
                long long ways = curr[b][s];
                if (ways == 0) {
                    continue;
                }
                for (int pick = 0; pick < b; ++pick) {
                    int ns = s + pick;
                    if (ns <= target_sum) {
                        next[pick][ns] += ways;
                    }
                }
            }
        }

        for (int b = 0; b <= initial_bound; ++b) {
            for (int s = 0; s <= target_sum; ++s) {
                curr[b][s] = next[b][s];
            }
        }
    }

    long long total = 0;
    for (int b = 0; b <= initial_bound; ++b) {
        total += curr[b][target_sum];
    }

    if (total > 2147483647LL) {
        return 2147483647;
    }
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_descending_compositions(int steps, int initial_bound, int target_sum)
{
    if (steps <= 0 || initial_bound <= 0 || target_sum < 0) {
        return 0;
    }

    const int rows = initial_bound + 1;
    const int cols = target_sum + 1;
    const int total_cells = rows * cols;

    unsigned long curr[rows][cols];
    unsigned long next[rows][cols];

    unsigned long *curr_flat = &curr[0][0];
    unsigned long *next_flat = &next[0][0];
    {
        int i = 0;
        while (i < total_cells) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(total_cells - i));
            vuint64m2_t vz = __riscv_vmv_v_x_u64m2(0UL, vl);
            __riscv_vse64_v_u64m2(curr_flat + i, vz, vl);
            __riscv_vse64_v_u64m2(next_flat + i, vz, vl);
            i += (int)vl;
        }
    }

    curr[initial_bound][0] = 1UL;

    for (int step = 0; step < steps; ++step) {
        {
            int i = 0;
            while (i < total_cells) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(total_cells - i));
                vuint64m2_t vz = __riscv_vmv_v_x_u64m2(0UL, vl);
                __riscv_vse64_v_u64m2(next_flat + i, vz, vl);
                i += (int)vl;
            }
        }

        for (int b = 1; b <= initial_bound; ++b) {
            unsigned long *src = &curr[b][0];
            for (int pick = 0; pick < b; ++pick) {
                unsigned long *dst = &next[pick][pick];
                int count = cols - pick;
                int s = 0;
                while (s < count) {
                    size_t vl = __riscv_vsetvl_e64m2((size_t)(count - s));
                    vuint64m2_t vsrc = __riscv_vle64_v_u64m2(src + s, vl);
                    vuint64m2_t vdst = __riscv_vle64_v_u64m2(dst + s, vl);
                    vuint64m2_t vsum = __riscv_vadd_vv_u64m2(vdst, vsrc, vl);
                    __riscv_vse64_v_u64m2(dst + s, vsum, vl);
                    s += (int)vl;
                }
            }
        }

        {
            int i = 0;
            while (i < total_cells) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(total_cells - i));
                vuint64m2_t v = __riscv_vle64_v_u64m2(next_flat + i, vl);
                __riscv_vse64_v_u64m2(curr_flat + i, v, vl);
                i += (int)vl;
            }
        }
    }

    unsigned long total = 0UL;
    for (int b = 0; b <= initial_bound; ++b) {
        total += curr[b][target_sum];
        if (total > 2147483647UL) {
            return 2147483647;
        }
    }

    return (int)total;
}
