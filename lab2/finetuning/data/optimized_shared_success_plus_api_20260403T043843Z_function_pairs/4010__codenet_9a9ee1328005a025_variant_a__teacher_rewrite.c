/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4010
 * Dataset record id: teacher::codenet_9a9ee1328005a025_variant_a::grounded_direct_v1
 * sample_id: codenet_9a9ee1328005a025_variant_a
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
long long count_k_sum_strided(const int *values, int value_count, int stride, int pick_count, int target_sum, long long *workspace) {
    if (values == 0 || workspace == 0 || value_count <= 0 || stride <= 0 || pick_count < 0 || target_sum < 0) {
        return 0;
    }

    int width = target_sum + 1;
    for (int c = 0; c <= pick_count; ++c) {
        int base = c * width;
        for (int s = 0; s <= target_sum; ++s) {
            workspace[base + s] = 0;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < value_count; ++i) {
        int v = values[i * stride];
        if (v < 0 || v > target_sum) {
            continue;
        }

        int max_pick_here = i + 1;
        if (max_pick_here > pick_count) {
            max_pick_here = pick_count;
        }

        for (int c = max_pick_here; c >= 1; --c) {
            int cur_base = c * width;
            int prev_base = (c - 1) * width;
            for (int s = target_sum; s >= v; --s) {
                long long add = workspace[prev_base + (s - v)];
                if (add != 0) {
                    workspace[cur_base + s] += add;
                }
            }
        }
    }

    return workspace[pick_count * width + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_k_sum_strided(const int *values, int value_count, int stride, int pick_count, int target_sum, long long *workspace)
{
    if (values == 0 || workspace == 0 || value_count <= 0 || stride <= 0 || pick_count < 0 || target_sum < 0) {
        return 0;
    }

    int width = target_sum + 1;
    int64_t *ws = (int64_t *)workspace;
    for (int c = 0; c <= pick_count; ++c) {
        int64_t *row = ws + (c * width);
        int remaining = width;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(row + offset, vzero, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }
    ws[0] = 1;

    for (int i = 0; i < value_count; ++i) {
        int v = values[i * stride];
        if (v < 0 || v > target_sum) {
            continue;
        }

        int max_pick_here = i + 1;
        if (max_pick_here > pick_count) {
            max_pick_here = pick_count;
        }

        for (int c = max_pick_here; c >= 1; --c) {
            int64_t *cur = ws + (c * width);
            const int64_t *prev = ws + ((c - 1) * width);

            int s = v;
            while (s <= target_sum) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(target_sum - s + 1));
                vint64m1_t vdst = __riscv_vle64_v_i64m1(cur + s, vl);
                vint64m1_t vsrc = __riscv_vle64_v_i64m1(prev + (s - v), vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                __riscv_vse64_v_i64m1(cur + s, vsum, vl);
                s += (int)vl;
            }
        }
    }

    return ws[pick_count * width + target_sum];
}
