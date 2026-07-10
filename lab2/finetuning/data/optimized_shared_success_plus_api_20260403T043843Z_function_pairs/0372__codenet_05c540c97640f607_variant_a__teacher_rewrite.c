/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0372
 * Dataset record id: teacher::codenet_05c540c97640f607_variant_a::grounded_direct_v1
 * sample_id: codenet_05c540c97640f607_variant_a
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
long long count_strided_subset_sum(const int *values, int n, int pick_count, int target_sum, int stride, long long *workspace) {
    if (values == 0 || workspace == 0 || n <= 0 || pick_count < 0 || target_sum < 0 || stride <= 0) {
        return 0;
    }

    int width = target_sum + 1;
    for (int k = 0; k <= pick_count; ++k) {
        long long *row = workspace + k * width;
        for (int s = 0; s < width; ++s) {
            row[s] = 0;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int x = values[i];
        if (x < 0 || x > target_sum) {
            continue;
        }

        for (int k = pick_count; k >= 1; --k) {
            long long *cur = workspace + k * width;
            long long *prev = workspace + (k - 1) * width;
            for (int s = target_sum; s >= x; --s) {
                long long add = prev[s - x];
                if (add != 0) {
                    cur[s] += add;
                }
            }
        }
    }

    return workspace[pick_count * width + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_subset_sum(const int *values, int n, int pick_count, int target_sum, int stride, long long *workspace)
{
    if (values == 0 || workspace == 0 || n <= 0 || pick_count < 0 || target_sum < 0 || stride <= 0) {
        return 0;
    }

    int width = target_sum + 1;
    for (int k = 0; k <= pick_count; ++k) {
        long long *row = workspace + k * width;
        int s = 0;
        while (s < width) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(width - s));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(row + s), vz, vl);
            s += (int)vl;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int x = values[i];
        if (x < 0 || x > target_sum) {
            continue;
        }

        int span = target_sum - x + 1;
        for (int k = pick_count; k >= 1; --k) {
            long long *cur = workspace + k * width;
            long long *prev = workspace + (k - 1) * width;
            long long *curx = cur + x;
            int off = 0;
            while (off < span) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(span - off));
                vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)(curx + off), vl);
                vint64m1_t vadd = __riscv_vle64_v_i64m1((const int64_t *)(prev + off), vl);
                vint64m1_t vout = __riscv_vadd_vv_i64m1(vcur, vadd, vl);
                __riscv_vse64_v_i64m1((int64_t *)(curx + off), vout, vl);
                off += (int)vl;
            }
        }
    }

    return workspace[pick_count * width + target_sum];
}
