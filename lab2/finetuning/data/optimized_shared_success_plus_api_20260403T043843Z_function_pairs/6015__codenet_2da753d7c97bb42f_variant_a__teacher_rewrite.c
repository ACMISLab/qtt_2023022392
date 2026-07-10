/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6015
 * Dataset record id: teacher::codenet_2da753d7c97bb42f_variant_a::whitelist_strict_v1
 * sample_id: codenet_2da753d7c97bb42f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int update_and_track_strided_positive_sum(
    int *nums,
    int nums_size,
    const int *query_index,
    const int *query_delta,
    int queries_size,
    int stride,
    int threshold,
    long long *out_sum
) {
    if (!nums || !query_index || !query_delta || !out_sum || nums_size < 0 || queries_size < 0 || stride <= 0) {
        return 0;
    }

    long long active_sum = 0;
    for (int i = 0; i < nums_size; ++i) {
        if ((i % stride) == 0 && nums[i] > threshold) {
            active_sum += nums[i];
        }
    }

    for (int q = 0; q < queries_size; ++q) {
        int idx = query_index[q];
        if (idx >= 0 && idx < nums_size) {
            int *cell = nums + idx;
            int old_value = *cell;

            if ((idx % stride) == 0 && old_value > threshold) {
                active_sum -= old_value;
            }

            *cell = old_value + query_delta[q];

            if ((idx % stride) == 0 && *cell > threshold) {
                active_sum += *cell;
            }
        }
        out_sum[q] = active_sum;
    }

    return queries_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_and_track_strided_positive_sum(int *nums, int nums_size, const int *query_index, const int *query_delta, int queries_size, int stride, int threshold, long long *out_sum)
{
    if (!nums || !query_index || !query_delta || !out_sum || nums_size < 0 || queries_size < 0 || stride <= 0) {
        return 0;
    }

    long long active_sum = 0;
    int selected_count = (nums_size > 0) ? ((nums_size - 1) / stride + 1) : 0;

    if (selected_count > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        const size_t vlblock = __riscv_vsetvl_e32m1((size_t)selected_count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlblock);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlblock);

        int pos = 0;
        for (; pos + (int)vlblock <= selected_count; pos += (int)vlblock) {
            const int *base = nums + pos * stride;
            vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vlblock);
            vbool32_t keep = __riscv_vmsgt_vx_i32m1_b32(vsrc, threshold, vlblock);
            vint32m1_t vsel32 = __riscv_vmerge_vvm_i32m1(vzero32, vsrc, keep, vlblock);
            vint64m2_t vwide = __riscv_vwadd_vx_i64m2(vsel32, 0, vlblock);
            vacc = __riscv_vadd_vv_i64m2(vacc, vwide, vlblock);
        }

        for (; pos < selected_count; ++pos) {
            int value = nums[pos * stride];
            if (value > threshold) {
                active_sum += (long long)value;
            }
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlblock);
        vint64m1_t vreduce = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlblock);
        int64_t partial = 0;
        __riscv_vse64_v_i64m1(&partial, vreduce, 1);
        active_sum += (long long)partial;
    }

    for (int q = 0; q < queries_size; ++q) {
        int idx = query_index[q];
        if (idx >= 0 && idx < nums_size) {
            int *cell = nums + idx;
            int old_value = *cell;

            if ((idx % stride) == 0 && old_value > threshold) {
                active_sum -= old_value;
            }

            *cell = old_value + query_delta[q];

            if ((idx % stride) == 0 && *cell > threshold) {
                active_sum += *cell;
            }
        }
        out_sum[q] = active_sum;
    }

    return queries_size;
}
