/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1356
 * Dataset record id: teacher::codenet_30aa73fa862df736_variant_b::grounded_direct_v1
 * sample_id: codenet_30aa73fa862df736_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void blocked_matmul_scalar(const float *a, const float *b, float *c,
                           int m, int n, int k,
                           int lda, int ldb, int ldc, int tile) {
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) return;
    if (tile <= 0) tile = 8;

    int ii = 0;
    while (ii < m) {
        int i_end = ii + tile;
        if (i_end > m) i_end = m;

        int jj = 0;
        while (jj < n) {
            int j_end = jj + tile;
            if (j_end > n) j_end = n;

            int i = ii;
            while (i < i_end) {
                int j = jj;
                while (j < j_end) {
                    c[i * ldc + j] = 0.0f;
                    j++;
                }
                i++;
            }

            int kk = 0;
            while (kk < k) {
                int k_end = kk + tile;
                if (k_end > k) k_end = k;

                i = ii;
                while (i < i_end) {
                    int j = jj;
                    while (j < j_end) {
                        float acc = c[i * ldc + j];
                        int p = kk;
                        const float *pa = a + i * lda + p;
                        const float *pb = b + p * ldb + j;
                        while (p < k_end) {
                            acc += (*pa) * (*pb);
                            pa++;
                            pb += ldb;
                            p++;
                        }
                        c[i * ldc + j] = acc;
                        j++;
                    }
                    i++;
                }

                kk = k_end;
            }

            jj = j_end;
        }

        ii = i_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul_scalar(const float *a, const float *b, float *c, int m, int n, int k, int lda, int ldb, int ldc, int tile)
{
    if (!a || !b || !c || m <= 0 || n <= 0 || k <= 0) return;
    if (tile <= 0) tile = 8;

    int ii = 0;
    while (ii < m) {
        int i_end = ii + tile;
        if (i_end > m) i_end = m;

        int jj = 0;
        while (jj < n) {
            int j_end = jj + tile;
            if (j_end > n) j_end = n;

            int i = ii;
            while (i < i_end) {
                int j = jj;
                while (j < j_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                    float *pc = c + i * ldc + j;
                    vfloat32m1_t czero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                    __riscv_vse32_v_f32m1(pc, czero, vl);
                    j += (int)vl;
                }
                i++;
            }

            int kk = 0;
            while (kk < k) {
                int k_end = kk + tile;
                if (k_end > k) k_end = k;

                i = ii;
                while (i < i_end) {
                    int j = jj;
                    while (j < j_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                        float *pc = c + i * ldc + j;
                        vfloat32m1_t acc = __riscv_vle32_v_f32m1(pc, vl);

                        int p = kk;
                        while (p < k_end) {
                            float a_val = a[i * lda + p];
                            const float *pb = b + p * ldb + j;
                            vfloat32m1_t vb = __riscv_vle32_v_f32m1(pb, vl);
                            vfloat32m1_t prod = __riscv_vfmul_vf_f32m1(vb, a_val, vl);
                            acc = __riscv_vfadd_vv_f32m1(acc, prod, vl);
                            p++;
                        }

                        __riscv_vse32_v_f32m1(pc, acc, vl);
                        j += (int)vl;
                    }
                    i++;
                }

                kk = k_end;
            }

            jj = j_end;
        }

        ii = i_end;
    }
}
