/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3082
 * Dataset record id: teacher::codenet_73fb3c01c25e8f13_variant_b::grounded_direct_v1
 * sample_id: codenet_73fb3c01c25e8f13_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int eliminate_banded_system(int n, int lda, double *a, double *b, int half_band) {
    for (int i = 0; i < n; ++i) {
        double pivot = a[i * lda + i];
        if (pivot > -1e-12 && pivot < 1e-12) {
            return -1;
        }

        int c0 = i;
        int c1 = i + half_band;
        if (c1 >= n) c1 = n - 1;

        for (int c = c0; c <= c1; ++c) {
            a[i * lda + c] /= pivot;
        }
        b[i] /= pivot;

        int r0 = i - half_band;
        if (r0 < 0) r0 = 0;
        int r1 = i + half_band;
        if (r1 >= n) r1 = n - 1;

        for (int r = r0; r <= r1; ++r) {
            if (r == i) {
                continue;
            }

            double factor = a[r * lda + i];
            if (factor == 0.0) {
                continue;
            }

            for (int c = c0; c <= c1; ++c) {
                a[r * lda + c] -= factor * a[i * lda + c];
            }
            b[r] -= factor * b[i];
            a[r * lda + i] = 0.0;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eliminate_banded_system(int n, int lda, double *a, double *b, int half_band)
{
    for (int i = 0; i < n; ++i) {
        double pivot = a[(size_t)i * (size_t)lda + (size_t)i];
        if (pivot > -1e-12 && pivot < 1e-12) {
            return -1;
        }

        int c0 = i;
        int c1 = i + half_band;
        if (c1 >= n) {
            c1 = n - 1;
        }

        int width = c1 - c0 + 1;
        double *row_i = a + (size_t)i * (size_t)lda + (size_t)c0;

        for (int off = 0; off < width; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(width - off));
            vfloat64m1_t vi = __riscv_vle64_v_f64m1(row_i + off, vl);
            vi = __riscv_vfdiv_vf_f64m1(vi, pivot, vl);
            __riscv_vse64_v_f64m1(row_i + off, vi, vl);
            off += (int)vl;
        }
        b[i] /= pivot;
        const double bi = b[i];

        int r0 = i - half_band;
        if (r0 < 0) {
            r0 = 0;
        }
        int r1 = i + half_band;
        if (r1 >= n) {
            r1 = n - 1;
        }

        for (int r = r0; r <= r1; ++r) {
            if (r == i) {
                continue;
            }

            double *row_r_base = a + (size_t)r * (size_t)lda;
            double factor = row_r_base[i];
            if (factor == 0.0) {
                continue;
            }

            double *row_r = row_r_base + (size_t)c0;
            for (int off = 0; off < width; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(width - off));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_r + off, vl);
                vfloat64m1_t vi = __riscv_vle64_v_f64m1(row_i + off, vl);
                vfloat64m1_t prod = __riscv_vfmul_vf_f64m1(vi, factor, vl);
                vr = __riscv_vfsub_vv_f64m1(vr, prod, vl);
                __riscv_vse64_v_f64m1(row_r + off, vr, vl);
                off += (int)vl;
            }

            b[r] -= factor * bi;
            row_r_base[i] = 0.0;
        }
    }

    return 0;
}
