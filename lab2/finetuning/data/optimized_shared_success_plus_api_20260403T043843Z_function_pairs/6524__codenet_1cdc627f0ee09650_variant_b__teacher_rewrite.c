/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6524
 * Dataset record id: teacher::codenet_1cdc627f0ee09650_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1cdc627f0ee09650_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int score_grid_conflicts(int rows, int cols,
                         const char board[rows][cols],
                         int box_rows, int box_cols,
                         int conflict[rows][cols]) {
    if (rows <= 0 || cols <= 0 || box_rows <= 0 || box_cols <= 0) {
        return -1;
    }

    int total_conflicts = 0;

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            conflict[i][j] = 0;
        }
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            char cur = board[i][j];
            if (cur == '.') {
                continue;
            }

            for (int jj = j + 1; jj < cols; jj++) {
                if (board[i][jj] == cur) {
                    conflict[i][j] += 1;
                    conflict[i][jj] += 1;
                    total_conflicts += 1;
                }
            }

            for (int ii = i + 1; ii < rows; ii++) {
                if (board[ii][j] == cur) {
                    conflict[i][j] += 1;
                    conflict[ii][j] += 1;
                    total_conflicts += 1;
                }
            }

            int r0 = (i / box_rows) * box_rows;
            int c0 = (j / box_cols) * box_cols;
            int r1 = r0 + box_rows;
            int c1 = c0 + box_cols;

            if (r1 > rows) {
                r1 = rows;
            }
            if (c1 > cols) {
                c1 = cols;
            }

            for (int ii = i; ii < r1; ii++) {
                int start_c = (ii == i) ? (j + 1) : c0;
                for (int jj = start_c; jj < c1; jj++) {
                    if (ii == i || jj == j) {
                        continue;
                    }
                    if (board[ii][jj] == cur) {
                        conflict[i][j] += 1;
                        conflict[ii][jj] += 1;
                        total_conflicts += 1;
                    }
                }
            }
        }
    }

    return total_conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_grid_conflicts(int rows, int cols, const char board[rows][cols], int box_rows, int box_cols, int conflict[rows][cols])
{
    if (rows <= 0 || cols <= 0 || box_rows <= 0 || box_cols <= 0) {
        return -1;
    }

    int total_conflicts = 0;

    for (int i = 0; i < rows; i++) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&conflict[i][j], vzero, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            char cur = board[i][j];
            if (cur == '.') {
                continue;
            }

            int cij = conflict[i][j];
            uint8_t cur_u = (uint8_t)cur;

            const uint8_t *rowp = (const uint8_t *)board[i];
            for (int jj = j + 1; jj < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - jj));
                vuint8mf4_t vrow = __riscv_vle8_v_u8mf4(rowp + jj, vl);
                vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(vrow, cur_u, vl);
                size_t hits = __riscv_vcpop_m_b32(m, vl);
                if (hits != 0) {
                    vint32m1_t vconf = __riscv_vle32_v_i32m1((const int32_t *)&conflict[i][jj], vl);
                    vint32m1_t vconf_inc = __riscv_vadd_vx_i32m1(vconf, 1, vl);
                    vconf = __riscv_vmerge_vvm_i32m1(vconf, vconf_inc, m, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&conflict[i][jj], vconf, vl);

                    cij += (int)hits;
                    total_conflicts += (int)hits;
                }
                jj += (int)vl;
            }

            ptrdiff_t board_stride = (ptrdiff_t)cols;
            ptrdiff_t conf_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
            for (int ii = i + 1; ii < rows;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - ii));
                vuint8mf4_t vcol = __riscv_vlse8_v_u8mf4((const uint8_t *)&board[ii][j], board_stride, vl);
                vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(vcol, cur_u, vl);
                size_t hits = __riscv_vcpop_m_b32(m, vl);
                if (hits != 0) {
                    vint32m1_t vconf = __riscv_vlse32_v_i32m1((const int32_t *)&conflict[ii][j], conf_stride, vl);
                    vint32m1_t vconf_inc = __riscv_vadd_vx_i32m1(vconf, 1, vl);
                    vconf = __riscv_vmerge_vvm_i32m1(vconf, vconf_inc, m, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)&conflict[ii][j], conf_stride, vconf, vl);

                    cij += (int)hits;
                    total_conflicts += (int)hits;
                }
                ii += (int)vl;
            }

            int r0 = (i / box_rows) * box_rows;
            int c0 = (j / box_cols) * box_cols;
            int r1 = r0 + box_rows;
            int c1 = c0 + box_cols;

            if (r1 > rows) {
                r1 = rows;
            }
            if (c1 > cols) {
                c1 = cols;
            }

            for (int ii = i; ii < r1; ii++) {
                int start_c = (ii == i) ? (j + 1) : c0;
                for (int jj = start_c; jj < c1; jj++) {
                    if (ii == i || jj == j) {
                        continue;
                    }
                    if (board[ii][jj] == cur) {
                        cij += 1;
                        conflict[ii][jj] += 1;
                        total_conflicts += 1;
                    }
                }
            }

            conflict[i][j] = cij;
        }
    }

    return total_conflicts;
}
