/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1970
 * Dataset record id: teacher::codenet_473fc1afe9f2bf7e_variant_b::grounded_direct_v1
 * sample_id: codenet_473fc1afe9f2bf7e_variant_b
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
void blocked_matmul_add(const float *a, const float *b, float *c,
                        int m, int n, int k,
                        int lda, int ldb, int ldc,
                        int block_size) {
    if (block_size < 1) {
        block_size = 1;
    }

    int ii = 0;
    while (ii < m) {
        int i_end = ii + block_size;
        if (i_end > m) {
            i_end = m;
        }

        int kk = 0;
        while (kk < k) {
            int k_end = kk + block_size;
            if (k_end > k) {
                k_end = k;
            }

            int jj = 0;
            while (jj < n) {
                int j_end = jj + block_size;
                if (j_end > n) {
                    j_end = n;
                }

                int i = ii;
                while (i < i_end) {
                    int p = k_end;
                    while (p > kk) {
                        --p;
                        float a_ip = a[i * lda + p];
                        int j = jj;
                        while (j < j_end) {
                            c[i * ldc + j] += a_ip * b[p * ldb + j];
                            ++j;
                        }
                    }
                    ++i;
                }

                jj = j_end;
            }

            kk = k_end;
        }

        ii = i_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul_add(const float *a, const float *b, float *c, int m, int n, int k, int lda, int ldb, int ldc, int block_size)
{
    if (block_size < 1) {
        block_size = 1;
    }

    int ii = 0;
    while (ii < m) {
        int i_end = ii + block_size;
        if (i_end > m) {
            i_end = m;
        }

        int kk = 0;
        while (kk < k) {
            int k_end = kk + block_size;
            if (k_end > k) {
                k_end = k;
            }

            int jj = 0;
            while (jj < n) {
                int j_end = jj + block_size;
                if (j_end > n) {
                    j_end = n;
                }

                int i = ii;
                while (i < i_end) {
                    const float *a_row = a + i * lda;
                    float *c_row = c + i * ldc;
                    int p = k_end;
                    while (p > kk) {
                        --p;
                        float a_ip = a_row[p];
                        const float *b_row = b + p * ldb;

                        int j = jj;
                        while (j < j_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                            vfloat32m1_t vb = __riscv_vle32_v_f32m1(b_row + j, vl);
                            vfloat32m1_t vc = __riscv_vle32_v_f32m1(c_row + j, vl);
                            vc = __riscv_vfmacc_vf_f32m1(vc, a_ip, vb, vl);
                            __riscv_vse32_v_f32m1(c_row + j, vc, vl);
                            j += (int)vl;
                        }
                    }
                    ++i;
                }

                jj = j_end;
            }

            kk = k_end;
        }

        ii = i_end;
    }
}
