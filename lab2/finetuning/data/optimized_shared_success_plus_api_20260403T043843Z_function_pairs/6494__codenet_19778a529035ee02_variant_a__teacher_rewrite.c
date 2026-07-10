/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6494
 * Dataset record id: teacher::codenet_19778a529035ee02_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19778a529035ee02_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long binary_insertion_clip_sum(int *data, int length, int stride, int min_value) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 1;
    while (i < length) {
        int key = data[i * stride];
        int lo = 0;
        int hi = i;

        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            int mid_val = data[mid * stride];
            if (mid_val <= key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        int insert_at = lo;
        int j = i - 1;
        while (j >= insert_at) {
            data[(j + 1) * stride] = data[j * stride];
            j--;
        }
        data[insert_at * stride] = key;
        i++;
    }

    long long sum = 0;
    int k = 0;
    while (k < length) {
        int v = data[k * stride];
        if (v < min_value) {
            v = min_value;
            data[k * stride] = v;
        }
        sum += (long long)v;
        k++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long binary_insertion_clip_sum(int *data, int length, int stride, int min_value)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 1;
    while (i < length) {
        int key = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        int lo = 0;
        int hi = i;

        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            int mid_val = data[(ptrdiff_t)mid * (ptrdiff_t)stride];
            if (mid_val <= key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        int insert_at = lo;
        int j = i - 1;
        if (j >= insert_at) {
            int span = j - insert_at + 1;
            int moved = 0;
            while (moved < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - moved));
                int chunk_end = j - moved;
                int chunk_start = chunk_end - (int)vl + 1;

                int *src = data + (ptrdiff_t)chunk_start * (ptrdiff_t)stride;
                int *dst = data + (ptrdiff_t)(chunk_start + 1) * (ptrdiff_t)stride;

                vint32m1_t v = __riscv_vlse32_v_i32m1(src, byte_stride, vl);
                __riscv_vsse32_v_i32m1(dst, byte_stride, v, vl);

                moved += (int)vl;
            }
        }

        data[(ptrdiff_t)insert_at * (ptrdiff_t)stride] = key;
        i++;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int k = 0;
    while (k < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - k));
        int *base = data + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vclip = __riscv_vmax_vx_i32m1(v, min_value, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vclip, vl);

        vint64m2_t vclip64 = __riscv_vwcvt_x_x_v_i64m2(vclip, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vclip64, vl);

        k += (int)vl;
    }

    vint64m1_t vred0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vred0, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, vred, 1);
    return (long long)sum64;
}
