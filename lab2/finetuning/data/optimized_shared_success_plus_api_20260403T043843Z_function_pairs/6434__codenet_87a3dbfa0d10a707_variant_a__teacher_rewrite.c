/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6434
 * Dataset record id: teacher::codenet_87a3dbfa0d10a707_variant_a::minimal_main_loop_v1
 * sample_id: codenet_87a3dbfa0d10a707_variant_a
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
int update_bins_from_stride(const int *src, int n, int stride, int *bins, int bin_count)
{
    if (src == 0 || bins == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    int reduction = 0;
    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];
        int idx = v % bin_count;
        if (idx < 0) {
            idx = -idx;
        }

        if (v >= 0) {
            bins[idx] += v;
        } else if (bins[idx] + v > 0) {
            bins[idx] += v;
        } else {
            bins[idx] = 0;
        }

        reduction += bins[idx];
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_bins_from_stride(const int *src, int n, int stride, int *bins, int bin_count)
{
    if (src == 0 || bins == 0 || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bin_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bins + i), vz, vl);
        i += (int)vl;
    }

    int reduction = 0;
    const ptrdiff_t s = (ptrdiff_t)stride;
    for (int i = 0; i < n; ++i) {
        const int v = src[(ptrdiff_t)i * s];
        int idx = v % bin_count;
        if (idx < 0) {
            idx = -idx;
        }

        int b = bins[idx];
        if (v >= 0) {
            b += v;
        } else if (b + v > 0) {
            b += v;
        } else {
            b = 0;
        }
        bins[idx] = b;
        reduction += b;
    }

    return reduction;
}
