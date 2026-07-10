/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6920
 * Dataset record id: teacher::codenet_81964a01c761ac85_variant_a::grounded_direct_v1
 * sample_id: codenet_81964a01c761ac85_variant_a
 * split: val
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
int count_bounded_subset_sums(const int *values, int n, int max_pick, int target, int *workspace) {
    if (values == 0 || workspace == 0 || n <= 0 || max_pick <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    for (int k = 0; k <= max_pick; ++k) {
        int *row = workspace + k * width;
        for (int s = 0; s <= target; ++s) {
            row[s] = 0;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v <= 0 || v > target) {
            continue;
        }
        for (int k = max_pick; k >= 1; --k) {
            int *curr = workspace + k * width;
            int *prev = workspace + (k - 1) * width;
            for (int s = target; s >= v; --s) {
                curr[s] += prev[s - v];
            }
        }
    }

    int count = 0;
    for (int k = 1; k <= max_pick; ++k) {
        count += workspace[k * width + target];
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bounded_subset_sums(const int *values, int n, int max_pick, int target, int *workspace)
{
    if (values == 0 || workspace == 0 || n <= 0 || max_pick <= 0 || target < 0) {
        return 0;
    }

    int width = target + 1;
    for (int k = 0; k <= max_pick; ++k) {
        int *row = workspace + k * width;
        int s = 0;
        while (s < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - s));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + s, vzero, vl);
            s += (int)vl;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = values[i];
        if (v <= 0 || v > target) {
            continue;
        }

        for (int k = max_pick; k >= 1; --k) {
            int *curr = workspace + k * width;
            int *prev = workspace + (k - 1) * width;

            int span = target - v + 1;
            int off = 0;
            while (off < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + v + off, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + off, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                __riscv_vse32_v_i32m1(curr + v + off, vsum, vl);
                off += (int)vl;
            }
        }
    }

    int count = 0;
    for (int k = 1; k <= max_pick; ++k) {
        count += workspace[k * width + target];
    }
    return count;
}
