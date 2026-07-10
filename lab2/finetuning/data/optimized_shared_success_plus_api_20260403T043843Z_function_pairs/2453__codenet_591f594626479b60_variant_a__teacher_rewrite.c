/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2453
 * Dataset record id: teacher::codenet_591f594626479b60_variant_a::grounded_direct_v1
 * sample_id: codenet_591f594626479b60_variant_a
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
int build_active_stride_chain(const int *values, int *next_idx, int n, int stride, int threshold, int *head_out) {
    if (head_out) {
        *head_out = -1;
    }
    if (values == 0 || next_idx == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        next_idx[i] = -1;
    }

    int head = -1;
    int prev = -1;
    int sum = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(values + i);
        int keep = (v >= threshold);

        if (!keep && i + 1 < n) {
            keep = (*(values + i + 1) > threshold);
        }

        if (keep) {
            if (prev >= 0) {
                next_idx[prev] = i;
            } else {
                head = i;
            }
            prev = i;
            sum += v;
        }
    }

    if (head_out) {
        *head_out = head;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_active_stride_chain(const int *values, int *next_idx, int n, int stride, int threshold, int *head_out)
{
    if (head_out) {
        *head_out = -1;
    }
    if (values == 0 || next_idx == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(next_idx + i, vneg1, vl);
        i += (int)vl;
    }

    int head = -1;
    int prev = -1;
    int sum = 0;

    for (int i = 0; i < n; i += stride) {
        int v = values[i];
        int keep = (v >= threshold);

        if (!keep && i + 1 < n) {
            keep = (values[i + 1] > threshold);
        }

        if (keep) {
            if (prev >= 0) {
                next_idx[prev] = i;
            } else {
                head = i;
            }
            prev = i;
            sum += v;
        }
    }

    if (head_out) {
        *head_out = head;
    }
    return sum;
}
