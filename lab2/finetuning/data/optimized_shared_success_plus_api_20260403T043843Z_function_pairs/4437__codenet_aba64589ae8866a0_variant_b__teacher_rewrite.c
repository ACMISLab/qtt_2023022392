/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4437
 * Dataset record id: teacher::codenet_aba64589ae8866a0_variant_b::grounded_direct_v1
 * sample_id: codenet_aba64589ae8866a0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void blocked_matmul(const double *a, const double *b, double *c, int m, int n, int p, int block_size) {
    if (!a || !b || !c || m <= 0 || n <= 0 || p <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            c[i * p + j] = 0.0;
        }
    }

    for (int ii = 0; ii < m; ii += block_size) {
        int i_max = ii + block_size;
        if (i_max > m) i_max = m;

        for (int kk = 0; kk < n; kk += block_size) {
            int k_max = kk + block_size;
            if (k_max > n) k_max = n;

            for (int jj = 0; jj < p; jj += block_size) {
                int j_max = jj + block_size;
                if (j_max > p) j_max = p;

                for (int i = ii; i < i_max; ++i) {
                    int a_row = i * n;
                    int c_row = i * p;

                    for (int k = kk; k < k_max; ++k) {
                        double aik = a[a_row + k];
                        int b_row = k * p;

                        for (int j = jj; j < j_max; ++j) {
                            c[c_row + j] += aik * b[b_row + j];
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul(const double *a, const double *b, double *c, int m, int n, int p, int block_size)
{
    if (!a || !b || !c || m <= 0 || n <= 0 || p <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 16;
    }

    for (int i = 0; i < m; ++i) {
        double *crow = c + (ptrdiff_t)i * (ptrdiff_t)p;
        for (int j = 0; j < p;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(p - j));
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(crow + j, vz, vl);
            j += (int)vl;
        }
    }

    for (int ii = 0; ii < m; ii += block_size) {
        int i_max = ii + block_size;
        if (i_max > m) i_max = m;

        for (int kk = 0; kk < n; kk += block_size) {
            int k_max = kk + block_size;
            if (k_max > n) k_max = n;

            for (int jj = 0; jj < p; jj += block_size) {
                int j_max = jj + block_size;
                if (j_max > p) j_max = p;

                for (int i = ii; i < i_max; ++i) {
                    const double *arow = a + (ptrdiff_t)i * (ptrdiff_t)n;
                    double *crow = c + (ptrdiff_t)i * (ptrdiff_t)p;
                    for (int k = kk; k < k_max; ++k) {
                        double aik = arow[k];
                        const double *brow = b + (ptrdiff_t)k * (ptrdiff_t)p;

                        for (int j = jj; j < j_max;) {
                            size_t vl = __riscv_vsetvl_e64m1((size_t)(j_max - j));
                            vfloat64m1_t vc = __riscv_vle64_v_f64m1(crow + j, vl);
                            vfloat64m1_t vb = __riscv_vle64_v_f64m1(brow + j, vl);
                            vc = __riscv_vfmacc_vf_f64m1(vc, aik, vb, vl);
                            __riscv_vse64_v_f64m1(crow + j, vc, vl);
                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}
