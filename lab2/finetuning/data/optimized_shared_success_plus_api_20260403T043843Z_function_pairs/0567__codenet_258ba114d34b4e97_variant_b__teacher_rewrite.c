/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0567
 * Dataset record id: teacher::codenet_258ba114d34b4e97_variant_b::grounded_direct_v1
 * sample_id: codenet_258ba114d34b4e97_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_fp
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
void blocked_matmul_f32(const float *restrict a,
                        const float *restrict b,
                        float *restrict c,
                        int rows,
                        int cols,
                        int inner,
                        int lda,
                        int ldb,
                        int ldc) {
    if (!a || !b || !c || rows <= 0 || cols <= 0 || inner <= 0) {
        return;
    }

    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            c[i * ldc + j] = 0.0f;
            j++;
        }
        i++;
    }

    const int block = 16;
    int bi = 0;
    while (bi < rows) {
        int i_end = bi + block;
        if (i_end > rows) i_end = rows;

        int bj = 0;
        while (bj < cols) {
            int j_end = bj + block;
            if (j_end > cols) j_end = cols;

            int bk = 0;
            while (bk < inner) {
                int k_end = bk + block;
                if (k_end > inner) k_end = inner;

                int ii = bi;
                while (ii < i_end) {
                    const float *a_row = a + ii * lda;
                    float *c_row = c + ii * ldc;

                    int kk = bk;
                    while (kk < k_end) {
                        float aval = a_row[kk];
                        const float *b_row = b + kk * ldb;

                        int jj = bj;
                        while (jj < j_end) {
                            c_row[jj] += aval * b_row[jj];
                            jj++;
                        }
                        kk++;
                    }
                    ii++;
                }
                bk = k_end;
            }
            bj = j_end;
        }
        bi = i_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul_f32(const float *restrict a, const float *restrict b, float *restrict c, int rows, int cols, int inner, int lda, int ldb, int ldc)
{
    if (!a || !b || !c || rows <= 0 || cols <= 0 || inner <= 0) {
        return;
    }

    int i = 0;
    while (i < rows) {
        float *c_row = c + i * ldc;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            __riscv_vse32_v_f32m1(c_row + j, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            j += (int)vl;
        }
        i++;
    }

    const int block = 16;
    int bi = 0;
    while (bi < rows) {
        int i_end = bi + block;
        if (i_end > rows) i_end = rows;

        int bj = 0;
        while (bj < cols) {
            int j_end = bj + block;
            if (j_end > cols) j_end = cols;

            int bk = 0;
            while (bk < inner) {
                int k_end = bk + block;
                if (k_end > inner) k_end = inner;

                int ii = bi;
                while (ii < i_end) {
                    const float *a_row = a + ii * lda;
                    float *c_row = c + ii * ldc;

                    int jj = bj;
                    while (jj < j_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - jj));
                        vfloat32m1_t vc = __riscv_vle32_v_f32m1(c_row + jj, vl);

                        int kk = bk;
                        while (kk < k_end) {
                            float aval = a_row[kk];
                            const float *b_row = b + kk * ldb;
                            vfloat32m1_t vb = __riscv_vle32_v_f32m1(b_row + jj, vl);
                            vc = __riscv_vfadd_vv_f32m1(vc, __riscv_vfmul_vf_f32m1(vb, aval, vl), vl);
                            kk++;
                        }

                        __riscv_vse32_v_f32m1(c_row + jj, vc, vl);
                        jj += (int)vl;
                    }
                    ii++;
                }
                bk = k_end;
            }
            bj = j_end;
        }
        bi = i_end;
    }
}
