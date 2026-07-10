/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2247
 * Dataset record id: teacher::codenet_51315a7c28ce1f2a_variant_a::grounded_direct_v1
 * sample_id: codenet_51315a7c28ce1f2a_variant_a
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
int reduce_stride_unique(const int *arr, unsigned int n, unsigned int stride, int duplicate_penalty, int unique_scale)
{
    unsigned int i, j;
    int total = 0;

    if (arr == 0 || n == 0) {
        return 0;
    }
    if (stride == 0) {
        stride = 1;
    }
    if (unique_scale < 1) {
        unique_scale = 1;
    }

    for (i = 0; i < n; i += stride) {
        int value = *(arr + i);
        int repeated = 0;

        for (j = i + stride; j < n; j += stride) {
            if (value == *(arr + j)) {
                repeated = 1;
                break;
            }
        }

        if (repeated) {
            int mag = value < 0 ? -value : value;
            total -= duplicate_penalty + mag;
        } else if (value >= 0) {
            total += value * unique_scale;
        } else {
            total += value;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_unique(const int *arr, unsigned int n, unsigned int stride, int duplicate_penalty, int unique_scale)
{
    unsigned int i;
    int total = 0;
    unsigned int step;
    ptrdiff_t byte_stride;

    if (arr == 0 || n == 0) {
        return 0;
    }

    step = (stride == 0) ? 1u : stride;
    if (unique_scale < 1) {
        unique_scale = 1;
    }
    byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    for (i = 0; i < n; i += step) {
        int value = arr[i];
        int repeated = 0;
        unsigned int j = i + step;

        while (j < n) {
            unsigned int remaining = n - j;
            unsigned int count = (remaining + step - 1u) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(arr + j), byte_stride, vl);
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, value, vl);
            if (__riscv_vcpop_m_b32(m_eq, vl) != 0) {
                repeated = 1;
                break;
            }

            {
                unsigned int delta = (unsigned int)vl * step;
                if (delta > (n - j)) {
                    j = n;
                } else {
                    j += delta;
                }
            }
        }

        if (repeated) {
            int mag = (value < 0) ? -value : value;
            total -= duplicate_penalty + mag;
        } else if (value >= 0) {
            total += value * unique_scale;
        } else {
            total += value;
        }
    }

    return total;
}
