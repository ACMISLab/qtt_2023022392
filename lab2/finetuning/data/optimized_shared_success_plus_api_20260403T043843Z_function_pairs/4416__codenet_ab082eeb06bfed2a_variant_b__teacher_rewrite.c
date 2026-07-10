/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4416
 * Dataset record id: teacher::codenet_ab082eeb06bfed2a_variant_b::grounded_direct_v1
 * sample_id: codenet_ab082eeb06bfed2a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void tiled_neighbor_accumulate(const float *a, float *b, float *c, int rows, int cols, int tile_rows, int tile_cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (tile_rows <= 0) tile_rows = 1;
    if (tile_cols <= 0) tile_cols = 1;

    int total = rows * cols;
    int p = 0;
    while (p < total) {
        b[p] = 0.0f;
        c[p] = 0.0f;
        p++;
    }

    b[0] = a[0];

    int br = 0;
    while (br < rows) {
        int r_end = br + tile_rows;
        if (r_end > rows) r_end = rows;

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile_cols;
            if (c_end > cols) c_end = cols;

            int r = br;
            while (r < r_end) {
                int col = bc;
                while (col < c_end) {
                    int idx = r * cols + col;
                    if (idx != 0) {
                        float up = (r > 0) ? b[idx - cols] : 0.0f;
                        float left = (col > 0) ? b[idx - 1] : 0.0f;
                        float diag = (r > 0 && col > 0) ? b[idx - cols - 1] : 0.0f;
                        b[idx] = a[idx] + 0.2f * (up + left + diag);
                    }
                    col++;
                }
                r++;
            }

            bc += tile_cols;
        }

        br += tile_rows;
    }

    int r = 0;
    while (r < rows) {
        int col = 0;
        while (col < cols) {
            float sum = 0.0f;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = col - 1;
                    while (cc <= col + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += b[rr * cols + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            c[r * cols + col] = sum;
            col++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_accumulate(const float *a, float *b, float *c, int rows, int cols, int tile_rows, int tile_cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (tile_rows <= 0) tile_rows = 1;
    if (tile_cols <= 0) tile_cols = 1;

    int total = rows * cols;
    int p = 0;
    while (p < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - p));
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(b + p, vz, vl);
        __riscv_vse32_v_f32m1(c + p, vz, vl);
        p += (int)vl;
    }

    b[0] = a[0];

    int br = 0;
    while (br < rows) {
        int r_end = br + tile_rows;
        if (r_end > rows) r_end = rows;

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile_cols;
            if (c_end > cols) c_end = cols;

            int r = br;
            while (r < r_end) {
                int col = bc;
                while (col < c_end) {
                    int idx = r * cols + col;
                    if (idx != 0) {
                        float up = (r > 0) ? b[idx - cols] : 0.0f;
                        float left = (col > 0) ? b[idx - 1] : 0.0f;
                        float diag = (r > 0 && col > 0) ? b[idx - cols - 1] : 0.0f;
                        b[idx] = a[idx] + 0.2f * (up + left + diag);
                    }
                    col++;
                }
                r++;
            }

            bc += tile_cols;
        }

        br += tile_rows;
    }

    for (int col = 0; col < cols; ++col) {
        float sum = 0.0f;
        int rr0 = 0;
        int rr1 = (rows > 1) ? 1 : 0;
        int cc_start = (col > 0) ? (col - 1) : col;
        int cc_end = (col + 1 < cols) ? (col + 1) : col;
        for (int rr = rr0; rr <= rr1; ++rr) {
            for (int cc = cc_start; cc <= cc_end; ++cc) {
                sum += b[rr * cols + cc];
            }
        }
        c[col] = sum;
    }

    for (int r = 1; r < rows - 1; ++r) {
        float sum_left = 0.0f;
        for (int rr = r - 1; rr <= r + 1; ++rr) {
            for (int cc = 0; cc <= (cols > 1 ? 1 : 0); ++cc) {
                sum_left += b[rr * cols + cc];
            }
        }
        c[r * cols] = sum_left;

        int col = 1;
        int interior_end = cols - 1;
        while (col < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - col));

            const float *row_up = b + (r - 1) * cols;
            const float *row_mid = b + r * cols;
            const float *row_dn = b + (r + 1) * cols;

            vfloat32m1_t u0 = __riscv_vle32_v_f32m1(row_up + col - 1, vl);
            vfloat32m1_t u1 = __riscv_vle32_v_f32m1(row_up + col, vl);
            vfloat32m1_t u2 = __riscv_vle32_v_f32m1(row_up + col + 1, vl);

            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(row_mid + col - 1, vl);
            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(row_mid + col, vl);
            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(row_mid + col + 1, vl);

            vfloat32m1_t d0 = __riscv_vle32_v_f32m1(row_dn + col - 1, vl);
            vfloat32m1_t d1 = __riscv_vle32_v_f32m1(row_dn + col, vl);
            vfloat32m1_t d2 = __riscv_vle32_v_f32m1(row_dn + col + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(u0, u1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, u2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

            __riscv_vse32_v_f32m1(c + r * cols + col, sum, vl);
            col += (int)vl;
        }

        if (cols > 1) {
            float sum_right = 0.0f;
            int col_r = cols - 1;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = col_r - 1; cc <= col_r; ++cc) {
                    sum_right += b[rr * cols + cc];
                }
            }
            c[r * cols + col_r] = sum_right;
        }
    }

    if (rows > 1) {
        int r = rows - 1;
        for (int col = 0; col < cols; ++col) {
            float sum = 0.0f;
            int rr0 = r - 1;
            int rr1 = r;
            int cc_start = (col > 0) ? (col - 1) : col;
            int cc_end = (col + 1 < cols) ? (col + 1) : col;
            for (int rr = rr0; rr <= rr1; ++rr) {
                for (int cc = cc_start; cc <= cc_end; ++cc) {
                    sum += b[rr * cols + cc];
                }
            }
            c[r * cols + col] = sum;
        }
    }
}
