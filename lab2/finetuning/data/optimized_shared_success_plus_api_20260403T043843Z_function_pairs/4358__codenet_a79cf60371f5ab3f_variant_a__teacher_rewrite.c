/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4358
 * Dataset record id: teacher::codenet_a79cf60371f5ab3f_variant_a::grounded_direct_v1
 * sample_id: codenet_a79cf60371f5ab3f_variant_a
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
int count_strided_combinations_sum(const int *values, int length, int pick_count, int target_sum, int stride, int *workspace) {
    if (!values || !workspace || length <= 0 || pick_count < 0 || target_sum < 0 || stride <= 0) {
        return 0;
    }

    if (pick_count > length) {
        return 0;
    }

    int cols = target_sum + 1;
    for (int k = 0; k <= pick_count; ++k) {
        int *row = workspace + k * cols;
        for (int s = 0; s <= target_sum; ++s) {
            row[s] = 0;
        }
    }

    workspace[0] = 1;

    for (int i = 0; i < length; ++i) {
        int v = values[i * stride];
        if (v < 0 || v > target_sum) {
            continue;
        }

        int max_k = i + 1;
        if (max_k > pick_count) {
            max_k = pick_count;
        }

        for (int k = max_k; k >= 1; --k) {
            int *cur = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;
            for (int s = target_sum; s >= v; --s) {
                cur[s] += prev[s - v];
            }
        }
    }

    return workspace[pick_count * cols + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_combinations_sum(const int *values, int length, int pick_count, int target_sum, int stride, int *workspace)
{
    if (!values || !workspace || length <= 0 || pick_count < 0 || target_sum < 0 || stride <= 0) {
        return 0;
    }

    if (pick_count > length) {
        return 0;
    }

    int cols = target_sum + 1;
    for (int k = 0; k <= pick_count; ++k) {
        int *row = workspace + k * cols;
        int s = 0;
        while (s < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - s));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + s), vz, vl);
            s += (int)vl;
        }
    }

    workspace[0] = 1;

    for (int i = 0; i < length; ++i) {
        int v = values[i * stride];
        if (v < 0 || v > target_sum) {
            continue;
        }

        int max_k = i + 1;
        if (max_k > pick_count) {
            max_k = pick_count;
        }

        for (int k = max_k; k >= 1; --k) {
            int *cur = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;

            int s = v;
            while (s <= target_sum) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target_sum - s + 1));

                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(cur + s), vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + (s - v)), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1((int32_t *)(cur + s), vsum, vl);

                s += (int)vl;
            }
        }
    }

    return workspace[pick_count * cols + target_sum];
}
