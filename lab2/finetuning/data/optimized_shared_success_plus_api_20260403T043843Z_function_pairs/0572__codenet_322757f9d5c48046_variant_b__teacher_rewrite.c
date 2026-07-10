/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0572
 * Dataset record id: teacher::codenet_322757f9d5c48046_variant_b::grounded_direct_v1
 * sample_id: codenet_322757f9d5c48046_variant_b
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
void block_power2_matmul(const float *a, const float *b, float *c,
                         int rows_a, int cols_b, int shared,
                         int stride_a, int stride_b, int stride_c) {
    int padded_shared = 1;
    while (padded_shared < shared) {
        padded_shared <<= 1;
    }

    int i = 0;
    while (i < rows_a) {
        int j = 0;
        while (j < cols_b) {
            c[i * stride_c + j] = 0.0f;
            j++;
        }
        i++;
    }

    const int bi_step = 4;
    const int bj_step = 4;
    const int bk_step = 8;

    int bi = 0;
    while (bi < rows_a) {
        int i_end = bi + bi_step;
        if (i_end > rows_a) {
            i_end = rows_a;
        }

        int bj = 0;
        while (bj < cols_b) {
            int j_end = bj + bj_step;
            if (j_end > cols_b) {
                j_end = cols_b;
            }

            int bk = 0;
            while (bk < padded_shared) {
                int k_end = bk + bk_step;
                if (k_end > padded_shared) {
                    k_end = padded_shared;
                }

                i = bi;
                while (i < i_end) {
                    int j = bj;
                    while (j < j_end) {
                        float acc = c[i * stride_c + j];
                        int k = bk;
                        while (k < k_end) {
                            if (k < shared) {
                                acc += a[i * stride_a + k] * b[k * stride_b + j];
                            }
                            k++;
                        }
                        c[i * stride_c + j] = acc;
                        j++;
                    }
                    i++;
                }

                bk += bk_step;
            }

            bj += bj_step;
        }

        bi += bi_step;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_power2_matmul(const float *a, const float *b, float *c, int rows_a, int cols_b, int shared, int stride_a, int stride_b, int stride_c)
{
    int padded_shared = 1;
    while (padded_shared < shared) {
        padded_shared <<= 1;
    }

    for (int i = 0; i < rows_a; i++) {
        float *c_row = c + i * stride_c;
        for (int j = 0; j < cols_b; j++) {
            c_row[j] = 0.0f;
        }
    }

    const int bi_step = 4;
    const int bj_step = 4;
    const int bk_step = 8;

    for (int bi = 0; bi < rows_a; bi += bi_step) {
        int i_end = bi + bi_step;
        if (i_end > rows_a) i_end = rows_a;

        for (int bj = 0; bj < cols_b; bj += bj_step) {
            int j_end = bj + bj_step;
            if (j_end > cols_b) j_end = cols_b;

            for (int bk = 0; bk < padded_shared; bk += bk_step) {
                int k_end = bk + bk_step;
                if (k_end > padded_shared) k_end = padded_shared;

                int k_eff_end = k_end;
                if (k_eff_end > shared) k_eff_end = shared;
                if (k_eff_end < bk) k_eff_end = bk;

                for (int i = bi; i < i_end; i++) {
                    const float *a_row = a + i * stride_a;
                    float *c_row = c + i * stride_c;

                    int j = bj;
                    while (j < j_end) {
                        unsigned long avl = (unsigned long)(j_end - j);
                        unsigned long vl = __riscv_vsetvl_e32m1(avl);

                        vfloat32m1_t vacc = __riscv_vle32_v_f32m1(c_row + j, vl);

                        for (int k = bk; k < k_eff_end; k++) {
                            float aik = a_row[k];
                            const float *b_row = b + k * stride_b;
                            vfloat32m1_t vb = __riscv_vle32_v_f32m1(b_row + j, vl);
                            vacc = __riscv_vfmacc_vf_f32m1(vacc, aik, vb, vl);
                        }

                        __riscv_vse32_v_f32m1(c_row + j, vacc, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }
}
