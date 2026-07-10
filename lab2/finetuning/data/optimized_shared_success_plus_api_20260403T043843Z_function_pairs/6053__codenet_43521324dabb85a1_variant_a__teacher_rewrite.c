/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6053
 * Dataset record id: teacher::codenet_43521324dabb85a1_variant_a::whitelist_strict_v1
 * sample_id: codenet_43521324dabb85a1_variant_a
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
int right_smaller_stride_reduce(const int *arr, int n, int stride, int threshold, int *out) {
    if (!arr || !out || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int smaller = 0;
        const int *current = arr + i;

        for (int j = i + stride; j < n; j += stride) {
            if (arr[j] < *current) {
                ++smaller;
            }
        }

        int updated = *current;
        if (smaller > threshold) {
            updated -= smaller;
        } else {
            updated += (threshold - smaller);
        }

        out[i] = updated;
        total += updated;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int right_smaller_stride_reduce(const int *arr, int n, int stride, int threshold, int *out)
{
    if (!arr || !out || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        int current_val = arr[i];

        int smaller = 0;
        int j = i + stride;
        if (j < n) {
            int first_remaining = ((n - 1 - j) / stride) + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)first_remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (j < n) {
                int remaining = ((n - 1 - j) / stride) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vs = __riscv_vlse32_v_i32m1(arr + j, byte_stride, vl);

                vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, current_val, vl);
                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero32, vone32, m_lt, vl);

                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vcnt, vl);
                j += (int)vl * stride;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            smaller = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
        }

        int updated = current_val;
        if (smaller > threshold) {
            updated -= smaller;
        } else {
            updated += (threshold - smaller);
        }

        out[i] = updated;
        total += updated;
    }

    return total;
}
