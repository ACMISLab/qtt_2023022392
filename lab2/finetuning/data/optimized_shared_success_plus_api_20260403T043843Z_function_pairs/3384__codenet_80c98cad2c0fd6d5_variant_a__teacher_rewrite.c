/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3384
 * Dataset record id: teacher::codenet_80c98cad2c0fd6d5_variant_a::grounded_direct_v1
 * sample_id: codenet_80c98cad2c0fd6d5_variant_a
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
int condense_signed_samples(int *arr, int size, int stride, int bias)
{
    if (arr == 0 || size <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int kept = 0;
    int reduction = 0;

    for (int i = 0; i < size; ++i) {
        int src = i * stride;
        int v = arr[src] + bias;

        if (v < -50) {
            v = -50;
        } else if (v > 49) {
            v = 49;
        }

        if (v <= 0 || (i % 3) == 0) {
            int j = kept - 1;
            while (j >= 0 && arr[j * stride] > v) {
                arr[(j + 1) * stride] = arr[j * stride];
                --j;
            }
            arr[(j + 1) * stride] = v;
            reduction += v;
            ++kept;
        } else {
            reduction -= (v >> 1);
        }
    }

    for (int i = kept; i < size; ++i) {
        arr[i * stride] = 0;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int condense_signed_samples(int *arr, int size, int stride, int bias)
{
    if (arr == 0 || size <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int kept = 0;
    int reduction = 0;

    for (int i = 0; i < size; ++i) {
        int src = i * stride;
        int v = arr[src] + bias;

        if (v < -50) {
            v = -50;
        } else if (v > 49) {
            v = 49;
        }

        if (v <= 0 || (i % 3) == 0) {
            int j = kept - 1;
            while (j >= 0 && arr[j * stride] > v) {
                arr[(j + 1) * stride] = arr[j * stride];
                --j;
            }
            arr[(j + 1) * stride] = v;
            reduction += v;
            ++kept;
        } else {
            reduction -= (v >> 1);
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = kept; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, zeros, vl);
        i += (int)vl;
    }

    return reduction;
}
