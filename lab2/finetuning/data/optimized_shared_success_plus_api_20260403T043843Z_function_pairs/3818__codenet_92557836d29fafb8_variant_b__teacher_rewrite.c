/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3818
 * Dataset record id: teacher::codenet_92557836d29fafb8_variant_b::grounded_direct_v1
 * sample_id: codenet_92557836d29fafb8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int build_common_run_matrix(const int *matrix_a, int rows_a, int cols_a,
                            const int *matrix_b, int rows_b, int cols_b,
                            int *score_matrix, int *work_row) {
    if (!matrix_a || !matrix_b || !score_matrix || !work_row) return 0;
    if (rows_a <= 0 || cols_a <= 0 || rows_b <= 0 || cols_b <= 0) return 0;

    int overall_max = 0;

    for (int ra = 0; ra < rows_a; ++ra) {
        const int *a_row = matrix_a + ra * cols_a;
        for (int rb = 0; rb < rows_b; ++rb) {
            const int *b_row = matrix_b + rb * cols_b;
            int best = 0;

            for (int j = 0; j <= cols_b; ++j) {
                work_row[j] = 0;
            }

            for (int ca = 0; ca < cols_a; ++ca) {
                int up_left = 0;
                for (int cb = 0; cb < cols_b; ++cb) {
                    int old = work_row[cb + 1];
                    if (a_row[ca] == b_row[cb]) {
                        work_row[cb + 1] = up_left + 1;
                        if (work_row[cb + 1] > best) {
                            best = work_row[cb + 1];
                        }
                    } else {
                        work_row[cb + 1] = 0;
                    }
                    up_left = old;
                }
            }

            score_matrix[ra * rows_b + rb] = best;
            if (best > overall_max) {
                overall_max = best;
            }
        }
    }

    return overall_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_common_run_matrix(const int *matrix_a, int rows_a, int cols_a,
                            const int *matrix_b, int rows_b, int cols_b,
                            int *score_matrix, int *work_row)
{
    if (!matrix_a || !matrix_b || !score_matrix || !work_row) return 0;
    if (rows_a <= 0 || cols_a <= 0 || rows_b <= 0 || cols_b <= 0) return 0;

    int overall_max = 0;

    for (int ra = 0; ra < rows_a; ++ra) {
        const int *a_row = matrix_a + (size_t)ra * (size_t)cols_a;
        for (int rb = 0; rb < rows_b; ++rb) {
            const int *b_row = matrix_b + (size_t)rb * (size_t)cols_b;

            for (int j = 0; j <= cols_b;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_b + 1 - j));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(work_row + j), vz, vl);
                j += (int)vl;
            }

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols_b);
            vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int ca = 0; ca < cols_a; ++ca) {
                int a_val = a_row[ca];
                int prev_scalar = 0;

                for (int j = 1; j <= cols_b;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_b - j + 1));
                    int next_prev_scalar = work_row[j + (int)vl - 1];

                    vint32m1_t dp_prev_block = __riscv_vle32_v_i32m1((const int32_t *)(work_row + j), vl);
                    vint32m1_t dp_prev_shift = __riscv_vslide1up_vx_i32m1(dp_prev_block, prev_scalar, vl);
                    prev_scalar = next_prev_scalar;

                    vint32m1_t vb_vec = __riscv_vle32_v_i32m1((const int32_t *)(b_row + (j - 1)), vl);
                    vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vb_vec, a_val, vl);

                    vint32m1_t plus1 = __riscv_vadd_vx_i32m1(dp_prev_shift, 1, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t dp_new = __riscv_vmerge_vvm_i32m1(vzero, plus1, m_eq, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(work_row + j), dp_new, vl);
                    vbest = __riscv_vmax_vv_i32m1(vbest, dp_new, vl);

                    j += (int)vl;
                }
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vzero, vlmax);
            int best = 0;
            __riscv_vse32_v_i32m1((int32_t *)&best, vred, 1);

            score_matrix[(size_t)ra * (size_t)rows_b + (size_t)rb] = best;
            if (best > overall_max) overall_max = best;
        }
    }

    return overall_max;
}
