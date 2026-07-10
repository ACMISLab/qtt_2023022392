/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3748
 * Dataset record id: teacher::codenet_902ea162bd09bf98_variant_b::grounded_direct_v1
 * sample_id: codenet_902ea162bd09bf98_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int prune_and_accumulate_matrix(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int max_dim = rows > cols ? rows : cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = (input[r][c] != 0) ? 1 : 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (output[r][c] == 0) {
                continue;
            }

            long long mag = (long long)input[r][c];
            if (mag < 0) {
                mag = -mag;
            }

            int step = (int)(mag % max_dim);
            if (step == 0) {
                step = 1;
            }

            for (int j = c + step; j < cols; j += step) {
                output[r][j] = 0;
            }
            for (int i = r + step; i < rows; i += step) {
                output[i][c] = 0;
            }
        }
    }

    int active = 0;
    const int block = 2;

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    if (output[r][c] == 0) {
                        continue;
                    }

                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            sum += input[nr][nc];
                        }
                    }

                    output[r][c] = sum;
                    ++active;
                }
            }
        }
    }

    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_accumulate_matrix(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int max_dim = rows > cols ? rows : cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = (input[r][c] != 0) ? 1 : 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (output[r][c] == 0) {
                continue;
            }

            long long mag = (long long)input[r][c];
            if (mag < 0) {
                mag = -mag;
            }

            int step = (int)(mag % max_dim);
            if (step == 0) {
                step = 1;
            }

            for (int j = c + step; j < cols; j += step) {
                output[r][j] = 0;
            }
            for (int i = r + step; i < rows; i += step) {
                output[i][c] = 0;
            }
        }
    }

    int active = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (output[r][c] == 0) {
                    continue;
                }
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += input[nr][nc];
                    }
                }
                output[r][c] = sum;
                ++active;
            }
        }
        return active;
    }

    for (int c = 0; c < cols; ++c) {
        if (output[0][c] == 0) {
            continue;
        }
        int sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                sum += input[nr][nc];
            }
        }
        output[0][c] = sum;
        ++active;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint32m4_t vactive = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        if (output[r][0] != 0) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                for (int dc = 0; dc <= 1; ++dc) {
                    int nc = dc;
                    sum += input[nr][nc];
                }
            }
            output[r][0] = sum;
            ++active;
        }

        if (output[r][cols - 1] != 0) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                for (int dc = -1; dc <= 0; ++dc) {
                    int nc = (cols - 1) + dc;
                    sum += input[nr][nc];
                }
            }
            output[r][cols - 1] = sum;
            ++active;
        }

        const int32_t *row_m1 = (const int32_t *)&input[r - 1][0];
        const int32_t *row_0 = (const int32_t *)&input[r][0];
        const int32_t *row_p1 = (const int32_t *)&input[r + 1][0];
        int32_t *out_row = (int32_t *)&output[r][0];

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));

            vint32m4_t t0 = __riscv_vle32_v_i32m4(row_m1 + (c - 1), vl);
            vint32m4_t t1 = __riscv_vle32_v_i32m4(row_m1 + c, vl);
            vint32m4_t t2 = __riscv_vle32_v_i32m4(row_m1 + (c + 1), vl);

            vint32m4_t m0 = __riscv_vle32_v_i32m4(row_0 + (c - 1), vl);
            vint32m4_t m1 = __riscv_vle32_v_i32m4(row_0 + c, vl);
            vint32m4_t m2 = __riscv_vle32_v_i32m4(row_0 + (c + 1), vl);

            vint32m4_t b0 = __riscv_vle32_v_i32m4(row_p1 + (c - 1), vl);
            vint32m4_t b1 = __riscv_vle32_v_i32m4(row_p1 + c, vl);
            vint32m4_t b2 = __riscv_vle32_v_i32m4(row_p1 + (c + 1), vl);

            vint32m4_t s = __riscv_vadd_vv_i32m4(t0, t1, vl);
            s = __riscv_vadd_vv_i32m4(s, t2, vl);
            s = __riscv_vadd_vv_i32m4(s, m0, vl);
            s = __riscv_vadd_vv_i32m4(s, m1, vl);
            s = __riscv_vadd_vv_i32m4(s, m2, vl);
            s = __riscv_vadd_vv_i32m4(s, b0, vl);
            s = __riscv_vadd_vv_i32m4(s, b1, vl);
            s = __riscv_vadd_vv_i32m4(s, b2, vl);

            vint32m4_t vmask = __riscv_vle32_v_i32m4(out_row + c, vl);
            vbool8_t mact = __riscv_vmsne_vx_i32m4_b8(vmask, 0, vl);
            __riscv_vse32_v_i32m4_m(mact, out_row + c, s, vl);
            vactive = __riscv_vadd_vx_i32m4_m(mact, vactive, 1, vl);

            c += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        if (output[rows - 1][c] == 0) {
            continue;
        }
        int sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = (rows - 1) + dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                sum += input[nr][nc];
            }
        }
        output[rows - 1][c] = sum;
        ++active;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vactive, vzero, vlmax);
    active += __riscv_vmv_x_s_i32m1_i32(vred);

    return active;
}
