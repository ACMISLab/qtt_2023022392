/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4403
 * Dataset record id: teacher::codenet_a9cff4abfb4b2821_variant_b::grounded_direct_v1
 * sample_id: codenet_a9cff4abfb4b2821_variant_b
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
int block_diagonal_neighborhood_accumulate(
    int rows,
    int cols,
    const int input[rows][cols],
    int radius,
    int output[rows][cols]
) {
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    const int tile = 8;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int limit = radius;
                    if (limit > r) {
                        limit = r;
                    }
                    if (limit > c) {
                        limit = c;
                    }

                    for (int d = 0; d <= limit; ++d) {
                        sum += input[r - d][c - d];
                    }

                    int up = (r > 0) ? input[r - 1][c] : input[r][c];
                    int left = (c > 0) ? input[r][c - 1] : input[r][c];
                    int right = (c + 1 < cols) ? input[r][c + 1] : input[r][c];

                    output[r][c] = sum + up + left + right;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_diagonal_neighborhood_accumulate(int rows, int cols, const int input[rows][cols], int radius, int output[rows][cols])
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    const int tile = 8;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_cur = input[r];
                const int *row_up = (r > 0) ? input[r - 1] : row_cur;

                int limit_r = radius;
                if (limit_r > r) {
                    limit_r = r;
                }

                int prefix_stop = c_end;
                if (prefix_stop > limit_r) {
                    prefix_stop = limit_r;
                }

                for (int c = bc; c < prefix_stop; ++c) {
                    int sum = 0;
                    int lim = limit_r;
                    if (lim > c) {
                        lim = c;
                    }
                    for (int d = 0; d <= lim; ++d) {
                        sum += input[r - d][c - d];
                    }
                    int up = row_up[c];
                    int left = (c > 0) ? row_cur[c - 1] : row_cur[c];
                    int right = (c + 1 < cols) ? row_cur[c + 1] : row_cur[c];
                    output[r][c] = sum + up + left + right;
                }

                int vec_start = bc;
                if (vec_start < limit_r) {
                    vec_start = limit_r;
                }
                if (vec_start < 1) {
                    vec_start = 1;
                }

                for (int c = prefix_stop; c < vec_start && c < c_end; ++c) {
                    int sum = 0;
                    int lim = limit_r;
                    if (lim > c) {
                        lim = c;
                    }
                    for (int d = 0; d <= lim; ++d) {
                        sum += input[r - d][c - d];
                    }
                    int up = row_up[c];
                    int left = (c > 0) ? row_cur[c - 1] : row_cur[c];
                    int right = (c + 1 < cols) ? row_cur[c + 1] : row_cur[c];
                    output[r][c] = sum + up + left + right;
                }

                int vec_stop = c_end;
                if (vec_stop > cols - 1) {
                    vec_stop = cols - 1;
                }

                int c = vec_start;
                while (c < vec_stop) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_stop - c));
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int d = 0; d <= limit_r; ++d) {
                        const int *row_diag = input[r - d];
                        vint32m1_t vdiag = __riscv_vle32_v_i32m1((const int32_t *)(row_diag + (c - d)), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vdiag, vl);
                    }

                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (c - 1)), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (c + 1)), vl);

                    vacc = __riscv_vadd_vv_i32m1(vacc, vup, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(output[r] + c), vacc, vl);
                    c += (int)vl;
                }

                for (int cc = (vec_stop > vec_start ? vec_stop : vec_start); cc < c_end; ++cc) {
                    int sum = 0;
                    int lim = limit_r;
                    if (lim > cc) {
                        lim = cc;
                    }
                    for (int d = 0; d <= lim; ++d) {
                        sum += input[r - d][cc - d];
                    }
                    int up = row_up[cc];
                    int left = (cc > 0) ? row_cur[cc - 1] : row_cur[cc];
                    int right = (cc + 1 < cols) ? row_cur[cc + 1] : row_cur[cc];
                    output[r][cc] = sum + up + left + right;
                }
            }
        }
    }

    return 0;
}
