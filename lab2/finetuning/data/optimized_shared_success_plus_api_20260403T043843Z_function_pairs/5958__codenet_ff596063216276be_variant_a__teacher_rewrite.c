/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5958
 * Dataset record id: teacher::codenet_ff596063216276be_variant_a::grounded_direct_v1
 * sample_id: codenet_ff596063216276be_variant_a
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
int build_strided_prefix(const int *src, int *prefix, int n, int stride) {
    if (src == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int band = 0;
    while ((long long)(band + 1) * (band + 1) <= (long long)n) {
        ++band;
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        if (i % stride == 0) {
            int v = *(src + i);
            if (v > band) {
                running += v - band;
            } else if (v < -band) {
                running += v + band;
            } else {
                running += v;
            }
        }
        *(prefix + i) = running;
    }

    return band;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prefix(const int *src, int *prefix, int n, int stride)
{
    if (src == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int band = 0;
    while ((long long)(band + 1) * (long long)(band + 1) <= (long long)n) {
        ++band;
    }

    int running = 0;
    if (stride == 1) {
        for (int i = 0; i < n; ++i) {
            int v = src[i];
            if (v > band) {
                running += v - band;
            } else if (v < -band) {
                running += v + band;
            } else {
                running += v;
            }
            prefix[i] = running;
        }
        return band;
    }

    for (int base = 0; base < n; base += stride) {
        int v = src[base];
        if (v > band) {
            running += v - band;
        } else if (v < -band) {
            running += v + band;
        } else {
            running += v;
        }

        int end = base + stride;
        if (end > n) end = n;
        for (int j = base; j < end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
            vint32m1_t vrun = __riscv_vmv_v_x_i32m1((int32_t)running, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prefix + j), vrun, vl);
            j += (int)vl;
        }
    }

    return band;
}
