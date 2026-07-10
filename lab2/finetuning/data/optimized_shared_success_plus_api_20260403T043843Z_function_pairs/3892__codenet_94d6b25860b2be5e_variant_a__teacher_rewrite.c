/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3892
 * Dataset record id: teacher::codenet_94d6b25860b2be5e_variant_a::grounded_direct_v1
 * sample_id: codenet_94d6b25860b2be5e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
unsigned int reduce_strided_remainder(const unsigned int *arr, int n, int stride, unsigned int seed)
{
    if (!arr || n <= 0 || stride <= 0) {
        return 0U;
    }

    int i = 0;
    unsigned int acc = seed;

    while (i < n) {
        unsigned int v = arr[i];

        if (v == 0U) {
            if (acc > 0U) {
                acc -= 1U;
            }
            i += stride;
            continue;
        }

        unsigned int x = acc;
        unsigned int y = v;

        if (x < y) {
            unsigned int t = x;
            x = y;
            y = t;
        }

        while (y != 0U) {
            unsigned int r = x % y;
            x = y;
            y = r;
        }

        if ((v & 1U) == 0U) {
            acc += x;
        } else if (acc > x) {
            acc -= x;
        } else {
            acc = x - acc;
        }

        i += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int reduce_strided_remainder(const unsigned int *arr, int n, int stride, unsigned int seed)
{
    if (!arr || n <= 0 || stride <= 0) {
        return 0U;
    }

    unsigned int acc = seed;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    int i = 0;
    while (i < n) {
        unsigned int v = arr[i];

        if (v == 0U) {
            int remaining = ((n - 1 - i) / stride) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const uint32_t *base = (const uint32_t *)(arr + i);
            vuint32m1_t vv = __riscv_vlse32_v_u32m1(base, byte_stride, vl);
            vbool32_t mnz = __riscv_vmsne_vx_u32m1_b32(vv, 0U, vl);
            long first_nz = __riscv_vfirst_m_b32(mnz, vl);
            size_t run = (first_nz < 0) ? vl : (size_t)first_nz;

            unsigned int dec = (unsigned int)run;
            if (acc > dec) {
                acc -= dec;
            } else {
                acc = 0U;
            }

            i += (int)(run * (size_t)stride);
            continue;
        }

        unsigned int x = acc;
        unsigned int y = v;

        if (x < y) {
            unsigned int t = x;
            x = y;
            y = t;
        }

        while (y != 0U) {
            unsigned int r = x % y;
            x = y;
            y = r;
        }

        if ((v & 1U) == 0U) {
            acc += x;
        } else if (acc > x) {
            acc -= x;
        } else {
            acc = x - acc;
        }

        i += stride;
    }

    return acc;
}
