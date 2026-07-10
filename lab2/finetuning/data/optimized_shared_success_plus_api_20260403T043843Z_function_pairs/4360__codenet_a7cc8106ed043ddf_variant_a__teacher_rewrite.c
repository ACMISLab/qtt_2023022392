/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4360
 * Dataset record id: teacher::codenet_a7cc8106ed043ddf_variant_a::grounded_direct_v1
 * sample_id: codenet_a7cc8106ed043ddf_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int masked_stride_reduce(const int *input, int length, const int *periods, int period_count, unsigned char *keep, int stride) {
    if (input == 0 || keep == 0 || length <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        keep[i] = 1;
    }
    keep[0] = 0;

    if (periods != 0) {
        for (int k = 0; k < period_count; ++k) {
            int p = periods[k];
            if (p <= 1) {
                continue;
            }
            for (int i = p - 1; i < length; i += p) {
                keep[i] = 0;
            }
        }
    }

    if (stride <= 0) {
        stride = 1;
    }

    int acc = 0;
    int pos = 0;
    for (int i = 1; i < length; ++i) {
        if (keep[i]) {
            pos += stride;
            while (pos >= length) {
                pos -= length;
            }
            int a = *(input + i);
            int b = *(input + pos);
            if (a >= b) {
                acc += a - b;
            } else {
                acc += b - a;
            }
        } else if ((i % 3) == 0) {
            acc -= *(input + i);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int masked_stride_reduce(const int *input, int length, const int *periods, int period_count, unsigned char *keep, int stride)
{
    if (input == 0 || keep == 0 || length <= 0) {
        return 0;
    }

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(length - i));
        vuint8m1_t vones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(keep + i), vones, vl);
        i += (int)vl;
    }
    keep[0] = 0;

    if (periods != 0) {
        for (int k = 0; k < period_count; ++k) {
            int p = periods[k];
            if (p <= 1) {
                continue;
            }
            for (int i = p - 1; i < length; i += p) {
                keep[i] = 0;
            }
        }
    }

    if (stride <= 0) {
        stride = 1;
    }

    int acc = 0;
    int pos = 0;
    for (i = 1; i < length; ++i) {
        if (keep[i]) {
            pos += stride;
            while (pos >= length) {
                pos -= length;
            }
            int a = *(input + i);
            int b = *(input + pos);
            if (a >= b) {
                acc += a - b;
            } else {
                acc += b - a;
            }
        } else if ((i % 3) == 0) {
            acc -= *(input + i);
        }
    }

    return acc;
}
