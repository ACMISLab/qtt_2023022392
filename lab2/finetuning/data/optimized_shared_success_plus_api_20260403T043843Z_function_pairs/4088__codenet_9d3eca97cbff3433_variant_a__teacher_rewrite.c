/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4088
 * Dataset record id: teacher::codenet_9d3eca97cbff3433_variant_a::grounded_direct_v1
 * sample_id: codenet_9d3eca97cbff3433_variant_a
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
int update_bins_from_dual_stream(const int *stream_a, int len_a,
                                 const int *stream_b, int len_b,
                                 int *bins, int bin_count,
                                 int stride, int threshold)
{
    if (!stream_a || !stream_b || !bins || len_a < 0 || len_b < 0 || bin_count <= 0 || stride <= 0)
        return 0;

    int upper = (len_a > len_b) ? len_a : len_b;
    int total_delta = 0;

    for (int i = 0; i < upper; ++i) {
        int value = 0;

        if (i < len_a)
            value += *(stream_a + i);

        if (i < len_b) {
            if ((i % stride) == 0)
                value += *(stream_b + i);
            else
                value -= *(stream_b + i);
        }

        int bin_idx = (i / stride) % bin_count;
        int prev = bins[bin_idx];

        if (value > threshold)
            bins[bin_idx] = prev + (value - threshold);
        else
            bins[bin_idx] = prev - (threshold - value);

        total_delta += bins[bin_idx] - prev;
    }

    for (int j = 0; j < bin_count; ++j) {
        if (bins[j] < 0)
            bins[j] = 0;
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_bins_from_dual_stream(const int *stream_a, int len_a, const int *stream_b, int len_b, int *bins, int bin_count, int stride, int threshold)
{
    if (!stream_a || !stream_b || !bins || len_a < 0 || len_b < 0 || bin_count <= 0 || stride <= 0)
        return 0;

    int upper = (len_a > len_b) ? len_a : len_b;
    int total_delta = 0;
    if (stride == 1) {
        int bin_idx = 0;
        for (int i = 0; i < upper; ++i) {
            int value = 0;
            if (i < len_a)
                value += stream_a[i];
            if (i < len_b)
                value += stream_b[i];

            int delta = value - threshold;
            bins[bin_idx] += delta;
            total_delta += delta;

            if (++bin_idx == bin_count)
                bin_idx = 0;
        }
    } else {
        int group_count = (upper + stride - 1) / stride;
        int bin_idx = 0;

        for (int g = 0; g < group_count; ++g) {
            int base = g * stride;
            int glen = upper - base;
            if (glen > stride)
                glen = stride;

            int a_len = len_a - base;
            if (a_len > glen)
                a_len = glen;
            if (a_len < 0)
                a_len = 0;

            int b_len = len_b - base;
            if (b_len > glen)
                b_len = glen;
            if (b_len < 0)
                b_len = 0;

            int sum_a = 0;
            if (a_len > 0) {
                const int *pa = stream_a + base;
                int remaining = a_len;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                int offset = 0;
                while (remaining >= (int)vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(pa + offset), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
                int tail = 0;
                for (int t = 0; t < remaining; ++t) {
                    tail += pa[offset + t];
                }
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t lane0 = 0;
                __riscv_vse32_v_i32m1(&lane0, vred, 1);
                sum_a = (int)lane0 + tail;
            }

            int sum_b = 0;
            int b0 = 0;
            if (b_len > 0) {
                const int *pb = stream_b + base;
                b0 = pb[0];
                int remaining = b_len;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                int offset = 0;
                while (remaining >= (int)vl) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(pb + offset), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
                int tail = 0;
                for (int t = 0; t < remaining; ++t) {
                    tail += pb[offset + t];
                }
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t lane0 = 0;
                __riscv_vse32_v_i32m1(&lane0, vred, 1);
                sum_b = (int)lane0 + tail;
            }

            int group_delta = sum_a - sum_b;
            if (b_len > 0)
                group_delta += b0 + b0;
            group_delta -= threshold * glen;

            bins[bin_idx] += group_delta;
            total_delta += group_delta;

            if (++bin_idx == bin_count)
                bin_idx = 0;
        }
    }

    for (int j = 0; j < bin_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(bins + j), vl);
        vint32m1_t vclamp = __riscv_vmax_vx_i32m1(v, 0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bins + j), vclamp, vl);
        j += (int)vl;
    }

    return total_delta;
}
