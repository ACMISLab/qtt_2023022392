/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2488
 * Dataset record id: teacher::codenet_5a12e233fabcff3c_variant_a::grounded_direct_v1
 * sample_id: codenet_5a12e233fabcff3c_variant_a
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
int compress_strided_signal(const int *data, int n, int stride, int spike_limit, int *sum_out) {
    if (data == 0 || sum_out == 0 || n <= 0 || stride <= 0 || spike_limit < 0) {
        return 0;
    }

    int all_nonnegative = 1;
    for (int i = 0; i < n; i += stride) {
        if (data[i] < 0) {
            all_nonnegative = 0;
            break;
        }
    }

    int reduced_sum = 0;
    int prev = data[0];

    for (int i = 0; i < n; i += stride) {
        int curr = data[i];
        if (i > 0) {
            int diff = curr - prev;
            int adiff = diff >= 0 ? diff : -diff;

            if (adiff > spike_limit && !all_nonnegative) {
                return 0;
            }

            if (adiff > spike_limit) {
                curr = (diff > 0) ? (prev + spike_limit) : (prev - spike_limit);
            }
        }

        reduced_sum += curr;
        prev = curr;
    }

    *sum_out = reduced_sum;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compress_strided_signal(const int *data, int n, int stride, int spike_limit, int *sum_out)
{
    if (data == 0 || sum_out == 0 || n <= 0 || stride <= 0 || spike_limit < 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    int all_nonnegative = 1;
    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *p = (const int32_t *)(data + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        if (__riscv_vcpop_m_b32(neg, vl) != 0) {
            all_nonnegative = 0;
            break;
        }
        idx += (int)vl;
    }

    int reduced_sum = 0;
    int prev = data[0];

    for (int i = 0; i < n; i += stride) {
        int curr = data[i];
        if (i > 0) {
            int diff = curr - prev;
            int adiff = diff >= 0 ? diff : -diff;

            if (adiff > spike_limit && !all_nonnegative) {
                return 0;
            }

            if (adiff > spike_limit) {
                curr = (diff > 0) ? (prev + spike_limit) : (prev - spike_limit);
            }
        }

        reduced_sum += curr;
        prev = curr;
    }

    *sum_out = reduced_sum;
    return 1;
}
