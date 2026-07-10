/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4552
 * Dataset record id: teacher::codenet_aff36c0f53d3a0bc_variant_b::grounded_direct_v1
 * sample_id: codenet_aff36c0f53d3a0bc_variant_b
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
int build_sudoku_constraint_map(
    int start_row,
    int start_col,
    char board[9][9],
    const int row_used[9][10],
    const int col_used[9][10],
    int score[9][9]
) {
    int contradictions = 0;

    if (start_row < 0) start_row = 0;
    if (start_row > 8) start_row = 8;
    if (start_col < 0) start_col = 0;
    if (start_col > 8) start_col = 8;

    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) {
            score[i][j] = 0;
        }
    }

    for (int step = 0; step < 81; ++step) {
        int idx = (start_row * 9 + start_col + step) % 81;
        int i = idx / 9;
        int j = idx % 9;

        if (board[i][j] != '.') {
            continue;
        }

        int block_used[10] = {0};
        int block_i = (i / 3) * 3;
        int block_j = (j / 3) * 3;

        for (int bi = 0; bi < 3; ++bi) {
            for (int bj = 0; bj < 3; ++bj) {
                char v = board[block_i + bi][block_j + bj];
                if (v >= '1' && v <= '9') {
                    block_used[v - '0'] = 1;
                }
            }
        }

        int row_gaps = 0;
        int col_gaps = 0;
        int candidates = 0;

        for (int d = 1; d <= 9; ++d) {
            if (row_used[i][d] == 0) {
                row_gaps++;
            }
            if (col_used[j][d] == 0) {
                col_gaps++;
            }
            if (row_used[i][d] || col_used[j][d] || block_used[d]) {
                continue;
            }
            candidates++;
        }

        int local_empty = 0;
        for (int ni = i - 1; ni <= i + 1; ++ni) {
            if (ni < 0 || ni >= 9) {
                continue;
            }
            for (int nj = j - 1; nj <= j + 1; ++nj) {
                if (nj < 0 || nj >= 9 || (ni == i && nj == j)) {
                    continue;
                }
                if (board[ni][nj] == '.') {
                    local_empty++;
                }
            }
        }

        if (candidates == 0) {
            score[i][j] = -1;
            contradictions++;
        } else {
            score[i][j] = (10 - candidates) * 24 + local_empty * 4 + row_gaps + col_gaps;
        }
    }

    return contradictions;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_sudoku_constraint_map(int start_row, int start_col, char board[9][9], const int row_used[9][10], const int col_used[9][10], int score[9][9])
{
    int contradictions = 0;

    if (start_row < 0) start_row = 0;
    if (start_row > 8) start_row = 8;
    if (start_col < 0) start_col = 0;
    if (start_col > 8) start_col = 8;

    for (int i = 0; i < 9; ++i) {
        int j = 0;
        while (j < 9) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(9 - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&score[i][j], vz, vl);
            j += (int)vl;
        }
    }

    for (int step = 0; step < 81; ++step) {
        int idx = (start_row * 9 + start_col + step) % 81;
        int i = idx / 9;
        int j = idx % 9;

        if (board[i][j] != '.') {
            continue;
        }

        int block_used[10] = {0};
        int block_i = (i / 3) * 3;
        int block_j = (j / 3) * 3;

        for (int bi = 0; bi < 3; ++bi) {
            for (int bj = 0; bj < 3; ++bj) {
                char v = board[block_i + bi][block_j + bj];
                if (v >= '1' && v <= '9') {
                    block_used[v - '0'] = 1;
                }
            }
        }

        size_t vl = __riscv_vsetvl_e32m1(9);
        vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&row_used[i][1], vl);
        vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)&col_used[j][1], vl);
        vint32m1_t vblk = __riscv_vle32_v_i32m1((const int32_t *)&block_used[1], vl);

        vbool32_t m_row_gap = __riscv_vmseq_vx_i32m1_b32(vrow, 0, vl);
        vbool32_t m_col_gap = __riscv_vmseq_vx_i32m1_b32(vcol, 0, vl);
        int row_gaps = (int)__riscv_vcpop_m_b32(m_row_gap, vl);
        int col_gaps = (int)__riscv_vcpop_m_b32(m_col_gap, vl);

        vint32m1_t vused = __riscv_vor_vv_i32m1(vrow, vcol, vl);
        vused = __riscv_vor_vv_i32m1(vused, vblk, vl);
        vbool32_t m_cand = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
        int candidates = (int)__riscv_vcpop_m_b32(m_cand, vl);

        int local_empty = 0;
        for (int ni = i - 1; ni <= i + 1; ++ni) {
            if (ni < 0 || ni >= 9) {
                continue;
            }
            for (int nj = j - 1; nj <= j + 1; ++nj) {
                if (nj < 0 || nj >= 9 || (ni == i && nj == j)) {
                    continue;
                }
                if (board[ni][nj] == '.') {
                    local_empty++;
                }
            }
        }

        if (candidates == 0) {
            score[i][j] = -1;
            contradictions++;
        } else {
            score[i][j] = (10 - candidates) * 24 + local_empty * 4 + row_gaps + col_gaps;
        }
    }

    return contradictions;
}
