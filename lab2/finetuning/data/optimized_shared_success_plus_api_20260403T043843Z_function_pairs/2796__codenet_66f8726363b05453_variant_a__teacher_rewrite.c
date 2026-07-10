/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2796
 * Dataset record id: teacher::codenet_66f8726363b05453_variant_a::grounded_direct_v1
 * sample_id: codenet_66f8726363b05453_variant_a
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
int reduce_unique_stride_sum(const int *arr, int n, int stride, int threshold, int *sum_out) {
    if (arr == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int sum = 0;
    int kept = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        int exists_before = 0;

        for (int j = i - stride; j >= 0; j -= stride) {
            if (*(arr + j) == v) {
                exists_before = 1;
                break;
            }
        }

        if (!exists_before && v >= threshold) {
            sum += v;
            kept += 1;
        }
    }

    *sum_out = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_unique_stride_sum(const int *arr, int n, int stride, int threshold, int *sum_out)
{
    if (arr == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int count = 0;
    for (int i = 0; i < n; i += stride) {
        count++;
    }

    int vals[count];
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(arr + k * stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(vals + k, vs, vl);
        k += (int)vl;
    }

    int sum = 0;
    int kept = 0;

    for (int k = 0; k < count; ++k) {
        int v = vals[k];
        int exists_before = 0;
        int j = 0;
        while (j < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - j));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(vals + j, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vprev, v, vl);
            if (__riscv_vcpop_m_b32(m, vl)) {
                exists_before = 1;
                break;
            }
            j += (int)vl;
        }

        if (!exists_before && v >= threshold) {
            sum += v;
            kept += 1;
        }
    }

    *sum_out = sum;
    return kept;
}
