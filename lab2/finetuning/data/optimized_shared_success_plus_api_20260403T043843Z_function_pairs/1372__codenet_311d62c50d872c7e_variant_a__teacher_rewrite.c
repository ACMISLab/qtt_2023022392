/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1372
 * Dataset record id: teacher::codenet_311d62c50d872c7e_variant_a::grounded_direct_v1
 * sample_id: codenet_311d62c50d872c7e_variant_a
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
int split_stride_reduce(const int *data, int length, int stride, int split_value, int *segment_sums, int max_segments)
{
    int pos = 0;
    int segment_start = 0;
    int segment_index = 0;
    int total = 0;

    if (data == 0 || segment_sums == 0 || length <= 0 || stride <= 0 || max_segments <= 0) {
        return 0;
    }

    while (pos < length && segment_index < max_segments) {
        if (data[pos] == split_value) {
            int q = segment_start;
            int seg_sum = 0;

            while (q < pos) {
                seg_sum += data[q];
                q += stride;
            }

            if (seg_sum < 0) {
                seg_sum = 0;
            } else if ((seg_sum & 1) != 0) {
                seg_sum += segment_index;
            }

            segment_sums[segment_index] = seg_sum;
            total += seg_sum;
            segment_index++;
            segment_start = pos + stride;
        }

        pos += stride;
    }

    if (segment_index < max_segments && segment_start < length) {
        int q = segment_start;
        int seg_sum = 0;

        while (q < length) {
            seg_sum += data[q];
            q += stride;
        }

        if (seg_sum < 0) {
            seg_sum = 0;
        } else if ((seg_sum & 1) != 0) {
            seg_sum += segment_index;
        }

        segment_sums[segment_index] = seg_sum;
        total += seg_sum;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_stride_reduce(const int *data, int length, int stride, int split_value, int *segment_sums, int max_segments)
{
    int pos = 0;
    int segment_start = 0;
    int segment_index = 0;
    int total = 0;

    if (data == 0 || segment_sums == 0 || length <= 0 || stride <= 0 || max_segments <= 0) {
        return 0;
    }

    const int32_t *data32 = (const int32_t *)data;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    while (pos < length && segment_index < max_segments) {
        if (data32[pos] == (int32_t)split_value) {
            int count = (pos - segment_start) / stride;
            int seg_sum = 0;

            if (count > 0) {
                const int32_t *base = data32 + segment_start;
                int remaining = count;
                ptrdiff_t idx = 0;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    const int32_t *p = base + idx * (ptrdiff_t)stride;
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                    idx += (ptrdiff_t)vl;
                    remaining -= (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                seg_sum = (int)__riscv_vmv_x_s_i32m1_i32(vres);
            }

            if (seg_sum < 0) {
                seg_sum = 0;
            } else if ((seg_sum & 1) != 0) {
                seg_sum += segment_index;
            }

            segment_sums[segment_index] = seg_sum;
            total += seg_sum;
            segment_index++;
            segment_start = pos + stride;
        }

        pos += stride;
    }

    if (segment_index < max_segments && segment_start < length) {
        int count = (length - segment_start + stride - 1) / stride;
        int seg_sum = 0;

        if (count > 0) {
            const int32_t *base = data32 + segment_start;
            int remaining = count;
            ptrdiff_t idx = 0;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                const int32_t *p = base + idx * (ptrdiff_t)stride;
                vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                idx += (ptrdiff_t)vl;
                remaining -= (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            seg_sum = (int)__riscv_vmv_x_s_i32m1_i32(vres);
        }

        if (seg_sum < 0) {
            seg_sum = 0;
        } else if ((seg_sum & 1) != 0) {
            seg_sum += segment_index;
        }

        segment_sums[segment_index] = seg_sum;
        total += seg_sum;
    }

    return total;
}
