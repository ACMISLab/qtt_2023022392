/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2915
 * Dataset record id: teacher::codenet_6bb6bab40721e905_variant_b::grounded_direct_v1
 * sample_id: codenet_6bb6bab40721e905_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int evaluate_queen_layout(int rows, int cols, const int board[rows][cols], int pressure[rows][cols]) {
    int conflicts = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            pressure[r][c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (board[r][c] == 0) {
                continue;
            }

            for (int j = c + 1; j < cols; ++j) {
                pressure[r][j] += 1;
                if (board[r][j] != 0) {
                    pressure[r][c] += 1;
                    pressure[r][j] += 1;
                    conflicts += 1;
                }
            }

            int i = r + 1;
            while (i < rows) {
                pressure[i][c] += 1;
                if (board[i][c] != 0) {
                    pressure[r][c] += 1;
                    pressure[i][c] += 1;
                    conflicts += 1;
                }
                ++i;
            }

            for (int i2 = r + 1, j2 = c + 1; i2 < rows && j2 < cols; ++i2, ++j2) {
                pressure[i2][j2] += 1;
                if (board[i2][j2] != 0) {
                    pressure[r][c] += 1;
                    pressure[i2][j2] += 1;
                    conflicts += 1;
                }
            }

            for (int i3 = r + 1, j3 = c - 1; i3 < rows && j3 >= 0; ++i3, --j3) {
                pressure[i3][j3] += 1;
                if (board[i3][j3] != 0) {
                    pressure[r][c] += 1;
                    pressure[i3][j3] += 1;
                    conflicts += 1;
                }
            }
        }
    }

    return conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_queen_layout(int rows, int cols, const int board[rows][cols], int pressure[rows][cols]) {
    int conflicts = 0;

    for (int r = 0; r < rows; ++r) {
        int32_t *prow = (int32_t *)&pressure[r][0];
        size_t remaining = (size_t)cols;
        int32_t *p = prow;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, vz, vl);
            p += vl;
            remaining -= vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *brow = &board[r][0];
        int32_t *prow = (int32_t *)&pressure[r][0];

        for (int c = 0; c < cols; ++c) {
            if (brow[c] == 0) {
                continue;
            }

            int start = c + 1;
            if (start < cols) {
                size_t remaining = (size_t)(cols - start);
                int32_t *pseg = prow + start;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t vp = __riscv_vle32_v_i32m1(pseg, vl);
                    vp = __riscv_vadd_vx_i32m1(vp, 1, vl);
                    __riscv_vse32_v_i32m1(pseg, vp, vl);
                    pseg += vl;
                    remaining -= vl;
                }

                for (int j = start; j < cols; ++j) {
                    if (brow[j] != 0) {
                        pressure[r][c] += 1;
                        pressure[r][j] += 1;
                        conflicts += 1;
                    }
                }
            }

            for (int i = r + 1; i < rows; ++i) {
                pressure[i][c] += 1;
                if (board[i][c] != 0) {
                    pressure[r][c] += 1;
                    pressure[i][c] += 1;
                    conflicts += 1;
                }
            }

            for (int i2 = r + 1, j2 = c + 1; i2 < rows && j2 < cols; ++i2, ++j2) {
                pressure[i2][j2] += 1;
                if (board[i2][j2] != 0) {
                    pressure[r][c] += 1;
                    pressure[i2][j2] += 1;
                    conflicts += 1;
                }
            }

            for (int i3 = r + 1, j3 = c - 1; i3 < rows && j3 >= 0; ++i3, --j3) {
                pressure[i3][j3] += 1;
                if (board[i3][j3] != 0) {
                    pressure[r][c] += 1;
                    pressure[i3][j3] += 1;
                    conflicts += 1;
                }
            }
        }
    }

    return conflicts;
}
