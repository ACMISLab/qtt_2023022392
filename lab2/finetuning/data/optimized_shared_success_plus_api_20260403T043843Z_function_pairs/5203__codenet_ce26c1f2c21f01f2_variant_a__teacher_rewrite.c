/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5203
 * Dataset record id: teacher::codenet_ce26c1f2c21f01f2_variant_a::grounded_direct_v1
 * sample_id: codenet_ce26c1f2c21f01f2_variant_a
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
int analyze_strided_values(const int *arr, int n, int stride, int *tag, long long *sum_unique, long long *sum_repeated)
{
    int i, j;
    long long unique_acc = 0;
    long long repeated_acc = 0;

    if (!arr || !tag || !sum_unique || !sum_repeated || n <= 0 || stride <= 0) {
        return -1;
    }

    for (i = 0; i < n; ++i) {
        tag[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        int current = *(arr + i);
        int has_later_repeat = 0;

        for (j = i + stride; j < n; j += stride) {
            if (current == *(arr + j)) {
                has_later_repeat = 1;
                break;
            }
        }

        if (has_later_repeat) {
            tag[i] = 2;
            repeated_acc += current;
        } else {
            tag[i] = 1;
            unique_acc += current;
        }
    }

    *sum_unique = unique_acc;
    *sum_repeated = repeated_acc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_strided_values(const int *arr, int n, int stride, int *tag, long long *sum_unique, long long *sum_repeated)
{
    if (!arr || !tag || !sum_unique || !sum_repeated || n <= 0 || stride <= 0) {
        return -1;
    }

    int t = 0;
    while (t < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - t));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(tag + t, vzero, vl);
        t += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    long long unique_acc = 0;
    long long repeated_acc = 0;

    for (int i = 0; i < n; i += stride) {
        int current = arr[i];
        int has_later_repeat = 0;
        int j = i + stride;

        while (j < n) {
            size_t remaining = (size_t)((((long long)n - (long long)j) + (long long)stride - 1LL) / (long long)stride);
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vnext = __riscv_vlse32_v_i32m1(arr + j, byte_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vnext, current, vl);

            if (__riscv_vcpop_m_b32(meq, vl) != 0) {
                has_later_repeat = 1;
                break;
            }

            j += (int)(vl * (size_t)stride);
        }

        if (has_later_repeat) {
            tag[i] = 2;
            repeated_acc += (long long)current;
        } else {
            tag[i] = 1;
            unique_acc += (long long)current;
        }
    }

    *sum_unique = unique_acc;
    *sum_repeated = repeated_acc;
    return 0;
}
