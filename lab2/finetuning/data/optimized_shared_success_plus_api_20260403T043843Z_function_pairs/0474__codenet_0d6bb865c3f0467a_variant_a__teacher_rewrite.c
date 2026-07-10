/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0474
 * Dataset record id: teacher::codenet_0d6bb865c3f0467a_variant_a::grounded_direct_v1
 * sample_id: codenet_0d6bb865c3f0467a_variant_a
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
int filter_unique_strided(const int *input, int length, int stride, int *output, long long *duplicate_accum)
{
    int read_idx = 0;
    int write_idx = 0;
    long long removed_sum = 0;

    if (duplicate_accum) {
        *duplicate_accum = 0;
    }
    if (!input || !output || length <= 0 || stride <= 0) {
        return 0;
    }

    while (read_idx < length) {
        int value = input[read_idx * stride];
        int run_end = read_idx + 1;

        while (run_end < length && input[run_end * stride] == value) {
            run_end++;
        }

        if (run_end - read_idx == 1) {
            output[write_idx] = value;
            write_idx++;
        } else {
            int t = read_idx;
            while (t < run_end) {
                removed_sum += input[t * stride];
                t++;
            }
        }

        read_idx = run_end;
    }

    if (duplicate_accum) {
        *duplicate_accum = removed_sum;
    }

    return write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_unique_strided(const int *input, int length, int stride, int *output, long long *duplicate_accum)
{
    int read_idx = 0;
    int write_idx = 0;
    long long removed_sum = 0;

    if (duplicate_accum) {
        *duplicate_accum = 0;
    }
    if (!input || !output || length <= 0 || stride <= 0) {
        return 0;
    }

    while (read_idx < length) {
        int value = input[read_idx * stride];
        int run_end = read_idx + 1;

        while (run_end < length) {
            int remaining = length - run_end;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            const int32_t *base = (const int32_t *)(input + (size_t)run_end * (size_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(v, value, vl);
            long first = __riscv_vfirst_m_b32(mismatch, vl);
            if (first < 0) {
                run_end += (int)vl;
            } else {
                run_end += (int)first;
                break;
            }
        }

        if (run_end - read_idx == 1) {
            output[write_idx] = value;
            write_idx++;
        } else {
            removed_sum += (long long)value * (long long)(run_end - read_idx);
        }

        read_idx = run_end;
    }

    if (duplicate_accum) {
        *duplicate_accum = removed_sum;
    }

    return write_idx;
}
