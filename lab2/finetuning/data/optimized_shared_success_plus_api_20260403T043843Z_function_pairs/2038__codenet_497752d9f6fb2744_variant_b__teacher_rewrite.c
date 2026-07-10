/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2038
 * Dataset record id: teacher::codenet_497752d9f6fb2744_variant_b::grounded_direct_v1
 * sample_id: codenet_497752d9f6fb2744_variant_b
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
int compute_constraint_pressure(const int board[9][9], int pressure[9][9]) {
    int row_used[9][10] = {{0}};
    int col_used[9][10] = {{0}};
    int box_used[9][10] = {{0}};
    int unresolved = 0;

    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            int v = board[r][c];
            if (v >= 1 && v <= 9) {
                int b = (r / 3) * 3 + (c / 3);
                row_used[r][v] = 1;
                col_used[c][v] = 1;
                box_used[b][v] = 1;
            }
        }
    }

    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            if (board[r][c] != 0) {
                pressure[r][c] = 0;
                continue;
            }

            int box = (r / 3) * 3 + (c / 3);
            int valid = 0;
            for (int d = 1; d <= 9; ++d) {
                if (row_used[r][d] || col_used[c][d] || box_used[box][d]) {
                    continue;
                }
                valid++;
            }

            int br = (r / 3) * 3;
            int bc = (c / 3) * 3;
            int block_filled = 0;
            for (int rr = br; rr < br + 3; ++rr) {
                const int *row_ptr = board[rr];
                for (int cc = bc; cc < bc + 3; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (row_ptr[cc] != 0) {
                        block_filled++;
                    }
                }
            }

            int rs = (r > 0) ? (r - 1) : r;
            int re = (r < 8) ? (r + 1) : r;
            int cs = (c > 0) ? (c - 1) : c;
            int ce = (c < 8) ? (c + 1) : c;
            int neighbor_filled = 0;
            for (int rr = rs; rr <= re; ++rr) {
                for (int cc = cs; cc <= ce; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (board[rr][cc] != 0) {
                        neighbor_filled++;
                    }
                }
            }

            pressure[r][c] = (9 - valid) * 12 + block_filled * 2 + neighbor_filled;
            unresolved++;
        }
    }

    return unresolved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_constraint_pressure(const int board[9][9], int pressure[9][9])
{
    int row_used[9][10] = {{0}};
    int col_used[9][10] = {{0}};
    int box_used[9][10] = {{0}};

    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            int v = board[r][c];
            if (v >= 1 && v <= 9) {
                int b = (r / 3) * 3 + (c / 3);
                row_used[r][v] = 1;
                col_used[c][v] = 1;
                box_used[b][v] = 1;
            }
        }
    }

    const int *flat = &board[0][0];
    const int total = 81;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    int chunk = (int)vlmax;
    int vec_end = total - (total % chunk);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = vsum;
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int i = 0; i < vec_end; i += chunk) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(flat + i), vlmax);
        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vcount = __riscv_vmerge_vvm_i32m1(vzero, vone, mzero, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcount, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int unresolved = __riscv_vmv_x_s_i32m1_i32(vred);
    for (int i = vec_end; i < total; ++i) {
        unresolved += (flat[i] == 0);
    }

    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            if (board[r][c] != 0) {
                pressure[r][c] = 0;
                continue;
            }

            int box = (r / 3) * 3 + (c / 3);
            int valid = 0;
            for (int d = 1; d <= 9; ++d) {
                if (row_used[r][d] || col_used[c][d] || box_used[box][d]) {
                    continue;
                }
                valid++;
            }

            int br = (r / 3) * 3;
            int bc = (c / 3) * 3;
            int block_filled = 0;
            for (int rr = br; rr < br + 3; ++rr) {
                const int *row_ptr = board[rr];
                for (int cc = bc; cc < bc + 3; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (row_ptr[cc] != 0) {
                        block_filled++;
                    }
                }
            }

            int rs = (r > 0) ? (r - 1) : r;
            int re = (r < 8) ? (r + 1) : r;
            int cs = (c > 0) ? (c - 1) : c;
            int ce = (c < 8) ? (c + 1) : c;
            int neighbor_filled = 0;
            for (int rr = rs; rr <= re; ++rr) {
                for (int cc = cs; cc <= ce; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (board[rr][cc] != 0) {
                        neighbor_filled++;
                    }
                }
            }

            pressure[r][c] = (9 - valid) * 12 + block_filled * 2 + neighbor_filled;
        }
    }

    return unresolved;
}
