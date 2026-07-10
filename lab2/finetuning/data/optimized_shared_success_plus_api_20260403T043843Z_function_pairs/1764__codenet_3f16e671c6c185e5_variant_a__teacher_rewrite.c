/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1764
 * Dataset record id: teacher::codenet_3f16e671c6c185e5_variant_a::grounded_direct_v1
 * sample_id: codenet_3f16e671c6c185e5_variant_a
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
int stride_weighted_mode(const int *x, int n, int stride, int threshold, int *mode_value, int *mode_weight)
{
    int hist[256];
    int i;
    int best_idx = 0;
    int best_w = -1;
    int total_w = 0;

    if (mode_value != 0) {
        *mode_value = 0;
    }
    if (mode_weight != 0) {
        *mode_weight = 0;
    }

    if (x == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < 256; ++i) {
        hist[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        const int *p = x + i;
        unsigned int idx = (unsigned int)(*p) & 255u;
        int w = (*p >= threshold) ? 2 : 1;
        hist[idx] += w;
        total_w += w;
    }

    for (i = 0; i < 256; ++i) {
        if (hist[i] > best_w || (hist[i] == best_w && i < best_idx)) {
            best_w = hist[i];
            best_idx = i;
        }
    }

    if (mode_value != 0) {
        *mode_value = best_idx;
    }
    if (mode_weight != 0) {
        *mode_weight = best_w;
    }

    return total_w;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_weighted_mode(const int *x, int n, int stride, int threshold, int *mode_value, int *mode_weight)
{
    int hist[256];
    int best_idx = 0;
    int best_w = -1;
    int total_w = 0;

    if (mode_value != 0) {
        *mode_value = 0;
    }
    if (mode_weight != 0) {
        *mode_weight = 0;
    }

    if (x == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < 256;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hist + i), vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; i += stride) {
        int v = x[i];
        unsigned int idx = (unsigned int)v & 255u;
        int w = (v >= threshold) ? 2 : 1;
        hist[idx] += w;
        total_w += w;
    }

    for (int i = 0; i < 256; ++i) {
        if (hist[i] > best_w || (hist[i] == best_w && i < best_idx)) {
            best_w = hist[i];
            best_idx = i;
        }
    }

    if (mode_value != 0) {
        *mode_value = best_idx;
    }
    if (mode_weight != 0) {
        *mode_weight = best_w;
    }

    return total_w;
}
