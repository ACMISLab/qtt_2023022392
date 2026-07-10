/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0442
 * Dataset record id: teacher::codenet_0a5802c410b33e28_variant_b::grounded_direct_v1
 * sample_id: codenet_0a5802c410b33e28_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void compute_local_match_map(int rows, int cols, const int a[rows][cols], const int b[rows][cols], int score[rows][cols]) {
    for (int bi = 0; bi < rows; bi += 4) {
        int i_limit = bi + 4;
        if (i_limit > rows) i_limit = rows;
        for (int bj = 0; bj < cols; bj += 4) {
            int j_limit = bj + 4;
            if (j_limit > cols) j_limit = cols;
            for (int i = bi; i < i_limit; ++i) {
                for (int j = bj; j < j_limit; ++j) {
                    int v = a[i][j];
                    int s = (v == b[i][j]) ? 3 : 0;
                    int r0 = (i > 0) ? (i - 1) : i;
                    int r1 = (i + 1 < rows) ? (i + 1) : i;
                    int c0 = (j > 0) ? (j - 1) : j;
                    int c1 = (j + 1 < cols) ? (j + 1) : j;

                    for (int r = r0; r <= r1; ++r) {
                        for (int c = c0; c <= c1; ++c) {
                            if (r == i && c == j) continue;
                            if (v == b[r][c]) ++s;
                        }
                    }
                    score[i][j] = s;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_local_match_map(int rows, int cols, const int a[rows][cols], const int b[rows][cols], int score[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        if (i == 0 || i == rows - 1 || cols < 3) {
            for (int j = 0; j < cols; ++j) {
                int v = a[i][j];
                int s = (v == b[i][j]) ? 3 : 0;
                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < rows) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;

                for (int r = r0; r <= r1; ++r) {
                    for (int c = c0; c <= c1; ++c) {
                        if (r == i && c == j) continue;
                        if (v == b[r][c]) {
                            ++s;
                        }
                    }
                }
                score[i][j] = s;
            }
            continue;
        }

        {
            int j = 0;
            int v = a[i][j];
            int s = (v == b[i][j]) ? 3 : 0;
            int r0 = i - 1;
            int r1 = i + 1;
            int c0 = j;
            int c1 = j + 1;
            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    if (r == i && c == j) continue;
                    if (v == b[r][c]) {
                        ++s;
                    }
                }
            }
            score[i][j] = s;
        }

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vint32m1_t va = __riscv_vle32_v_i32m1(&a[i][j], vl);
            vint32m1_t bmc = __riscv_vle32_v_i32m1(&b[i][j], vl);
            vint32m1_t bml = __riscv_vle32_v_i32m1(&b[i][j - 1], vl);
            vint32m1_t bmr = __riscv_vle32_v_i32m1(&b[i][j + 1], vl);

            vint32m1_t buc = __riscv_vle32_v_i32m1(&b[i - 1][j], vl);
            vint32m1_t bul = __riscv_vle32_v_i32m1(&b[i - 1][j - 1], vl);
            vint32m1_t bur = __riscv_vle32_v_i32m1(&b[i - 1][j + 1], vl);

            vint32m1_t bdc = __riscv_vle32_v_i32m1(&b[i + 1][j], vl);
            vint32m1_t bdl = __riscv_vle32_v_i32m1(&b[i + 1][j - 1], vl);
            vint32m1_t bdr = __riscv_vle32_v_i32m1(&b[i + 1][j + 1], vl);

            vbool32_t m_center = __riscv_vmseq_vv_i32m1_b32(va, bmc, vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t v_three = __riscv_vmv_v_x_i32m1(3, vl);
            vint32m1_t v_score = __riscv_vmerge_vvm_i32m1(v_zero, v_three, m_center, vl);

            vint32m1_t v_count = v_zero;

            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bml, vl), vl), vl);
            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bmr, vl), vl), vl);

            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, buc, vl), vl), vl);
            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bul, vl), vl), vl);
            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bur, vl), vl), vl);

            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bdc, vl), vl), vl);
            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bdl, vl), vl), vl);
            v_count = __riscv_vadd_vv_i32m1(v_count, __riscv_vmerge_vvm_i32m1(v_zero, v_one, __riscv_vmseq_vv_i32m1_b32(va, bdr, vl), vl), vl);

            v_score = __riscv_vadd_vv_i32m1(v_score, v_count, vl);
            __riscv_vse32_v_i32m1(&score[i][j], v_score, vl);

            j += (int)vl;
        }

        {
            int jj = cols - 1;
            int v = a[i][jj];
            int s = (v == b[i][jj]) ? 3 : 0;
            int r0 = i - 1;
            int r1 = i + 1;
            int c0 = jj - 1;
            int c1 = jj;
            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    if (r == i && c == jj) continue;
                    if (v == b[r][c]) {
                        ++s;
                    }
                }
            }
            score[i][jj] = s;
        }
    }
}
