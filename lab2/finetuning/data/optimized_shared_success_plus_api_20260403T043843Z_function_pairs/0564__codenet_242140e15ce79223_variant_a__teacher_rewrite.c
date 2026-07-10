/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0564
 * Dataset record id: teacher::codenet_242140e15ce79223_variant_a::grounded_direct_v1
 * sample_id: codenet_242140e15ce79223_variant_a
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
void build_augmented_row_features(const double *A, const double *b, double *B, double *features, int n, int lda, int ldb) {
    if (n <= 0) return;

    for (int i = 0; i < n; ++i) {
        int a_base = i * lda;
        int b_base = i * ldb;
        double acc = 0.0;

        for (int j = 0; j < n; ++j) {
            double v = A[a_base + j];
            B[b_base + j] = v;
            if ((j & 1) == 0) {
                acc += v;
            } else {
                acc -= 0.5 * v;
            }
        }

        B[b_base + n] = b[i];

        int j = 1;
        while (j <= n) {
            double left = B[b_base + j - 1];
            double right = B[b_base + j];
            acc += (left >= right) ? (left - right) : (right - left);
            j += 2;
        }

        if (B[b_base + n] > 0.0) {
            acc += 0.1 * B[b_base + n];
        } else {
            acc -= 0.2 * B[b_base + n];
        }

        features[i] = acc;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_augmented_row_features(const double *A, const double *b, double *B, double *features, int n, int lda, int ldb)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ++i) {
        int a_base = i * lda;
        int b_base = i * ldb;
        const double *a_row = A + a_base;
        double *b_row = B + b_base;
        size_t vl_init = __riscv_vsetvl_e64m1(1);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl_init);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(a_row + j, vl);
            __riscv_vse64_v_f64m1(b_row + j, v, vl);

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, (uint64_t)j, vl);
            vuint64m1_t parity = __riscv_vand_vx_u64m1(idx, 1ULL, vl);
            vbool64_t odd = __riscv_vmsne_vx_u64m1_b64(parity, 0, vl);

            vfloat64m1_t coeff_even = __riscv_vfmv_v_f_f64m1(1.0, vl);
            vfloat64m1_t coeff_odd = __riscv_vfmv_v_f_f64m1(-0.5, vl);
            vfloat64m1_t coeff = __riscv_vmerge_vvm_f64m1(coeff_even, coeff_odd, odd, vl);
            vfloat64m1_t vterm = __riscv_vfmul_vv_f64m1(v, coeff, vl);
            vacc = __riscv_vfredosum_vs_f64m1_f64m1(vterm, vacc, vl);
            j += (int)vl;
        }

        b_row[n] = b[i];

        {
            int term_count = (n + 1) / 2;
            long stride_bytes = (long)(2 * (int)sizeof(double));
            for (int k = 0; k < term_count; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(term_count - k));
                const double *left_ptr = b_row + (k * 2);
                const double *right_ptr = left_ptr + 1;
                vfloat64m1_t left_v = __riscv_vlse64_v_f64m1(left_ptr, stride_bytes, vl);
                vfloat64m1_t right_v = __riscv_vlse64_v_f64m1(right_ptr, stride_bytes, vl);
                vfloat64m1_t diff_v = __riscv_vfsub_vv_f64m1(left_v, right_v, vl);
                vfloat64m1_t abs_v = __riscv_vfabs_v_f64m1(diff_v, vl);
                vacc = __riscv_vfredosum_vs_f64m1_f64m1(abs_v, vacc, vl);
                k += (int)vl;
            }
        }

        double acc = __riscv_vfmv_f_s_f64m1_f64(vacc);
        if (b_row[n] > 0.0) {
            acc += 0.1 * b_row[n];
        } else {
            acc -= 0.2 * b_row[n];
        }

        features[i] = acc;
    }
}
