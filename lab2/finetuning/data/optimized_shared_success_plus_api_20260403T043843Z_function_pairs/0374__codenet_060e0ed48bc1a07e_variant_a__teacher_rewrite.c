/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0374
 * Dataset record id: teacher::codenet_060e0ed48bc1a07e_variant_a::grounded_direct_v1
 * sample_id: codenet_060e0ed48bc1a07e_variant_a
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
int filter_stride_compact_reduce(const int *input, int length, int stride, int pivot, int *output, long long *reduction_out) {
    int i, write_idx = 0;
    long long acc = 0;

    if (length <= 0 || stride <= 0) {
        if (reduction_out) {
            *reduction_out = 0;
        }
        return 0;
    }

    for (i = 0; i < length; i += stride) {
        int v = *(input + i);
        if (v >= pivot) {
            int adjusted = v - pivot;
            *(output + write_idx) = adjusted;
            write_idx++;
            acc += (long long)adjusted * write_idx;
        } else if ((i + 1) < length) {
            acc += (long long)(*(input + i + 1) - v);
        }
    }

    if (reduction_out) {
        *reduction_out = acc;
    }
    return write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_compact_reduce(const int *input, int length, int stride, int pivot, int *output, long long *reduction_out)
{
    int i, write_idx = 0;
    long long acc = 0;
    int64_t term_buf[64];
    int term_count = 0;

    if (length <= 0 || stride <= 0) {
        if (reduction_out) {
            *reduction_out = 0;
        }
        return 0;
    }

    for (i = 0; i < length; i += stride) {
        int v = *(input + i);
        int64_t term = 0;

        if (v >= pivot) {
            int adjusted = v - pivot;
            *(output + write_idx) = adjusted;
            write_idx++;
            term = (int64_t)adjusted * (int64_t)write_idx;
        } else if ((i + 1) < length) {
            term = (int64_t)(*(input + i + 1) - v);
        }

        term_buf[term_count++] = term;

        if (term_count == 64) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)term_count);
            vint64m1_t v = __riscv_vle64_v_i64m1(term_buf, vl);
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t s = __riscv_vredsum_vs_i64m1_i64m1(v, z, vl);
            acc += (long long)__riscv_vmv_x_s_i64m1_i64(s);
            term_count = 0;
        }
    }

    if (term_count > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)term_count);
        vint64m1_t v = __riscv_vle64_v_i64m1(term_buf, vl);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t s = __riscv_vredsum_vs_i64m1_i64m1(v, z, vl);
        acc += (long long)__riscv_vmv_x_s_i64m1_i64(s);
    }

    if (reduction_out) {
        *reduction_out = acc;
    }
    return write_idx;
}
