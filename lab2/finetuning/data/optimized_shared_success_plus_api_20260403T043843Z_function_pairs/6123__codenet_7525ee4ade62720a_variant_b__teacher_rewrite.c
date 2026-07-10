/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6123
 * Dataset record id: teacher::codenet_7525ee4ade62720a_variant_b::whitelist_strict_v1
 * sample_id: codenet_7525ee4ade62720a_variant_b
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
void blockwise_neighborhood_rank(const int *input, int *output, int rows, int cols, int block_h, int block_w) {
    if (!input || !output || input == output || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = input + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += row_ptr[cc];
                }
            }

            output[r * cols + c] = sum;
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int bh = (br + block_h <= rows) ? block_h : (rows - br);

        for (int bc = 0; bc < cols; bc += block_w) {
            int bw = (bc + block_w <= cols) ? block_w : (cols - bc);
            int n = bh * bw;

            for (int pass = 0; pass < n - 1; ++pass) {
                int active = n - 1 - pass;

                for (int k = 0; k < active; ++k) {
                    int p0 = k;
                    int p1 = k + 1;

                    int r_idx0 = br + p0 / bw;
                    int c_idx0 = bc + p0 % bw;
                    int r_idx1 = br + p1 / bw;
                    int c_idx1 = bc + p1 % bw;

                    int *a = output + r_idx0 * cols + c_idx0;
                    int *b = output + r_idx1 * cols + c_idx1;

                    if (*a < *b) {
                        int tmp = *a;
                        *a = *b;
                        *b = tmp;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_neighborhood_rank(const int *input, int *output, int rows, int cols, int block_h, int block_w)
{
    if (!input || !output || input == output || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row0;
        const int *row1;
        const int *row2 = 0;
        if (rows == 1) {
            row0 = input;
            row1 = 0;
        } else if (r == 0) {
            row0 = input;
            row1 = input + cols;
        } else if (r == rows - 1) {
            row0 = input + (ptrdiff_t)(rows - 2) * cols;
            row1 = input + (ptrdiff_t)(rows - 1) * cols;
        } else {
            row0 = input + (ptrdiff_t)(r - 1) * cols;
            row1 = input + (ptrdiff_t)r * cols;
            row2 = input + (ptrdiff_t)(r + 1) * cols;
        }

        int *out_row = output + (ptrdiff_t)r * cols;

        if (cols == 1) {
            int sum = row0[0];
            if (row1) {
                sum += row1[0];
            }
            if (row2) {
                sum += row2[0];
            }
            out_row[0] = sum;
            continue;
        }

        {
            int sum0 = row0[0] + row0[1];
            if (row1) {
                sum0 += row1[0] + row1[1];
            }
            if (row2) {
                sum0 += row2[0] + row2[1];
            }
            out_row[0] = sum0;

            int last = cols - 1;
            int sum_last = row0[last] + row0[last - 1];
            if (row1) {
                sum_last += row1[last] + row1[last - 1];
            }
            if (row2) {
                sum_last += row2[last] + row2[last - 1];
            }
            out_row[last] = sum_last;
        }

        if (cols >= 3) {
            for (int c = 1; c < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                const int32_t *base0 = (const int32_t *)(row0 + c);
                vint32m1_t v0l = __riscv_vle32_v_i32m1(base0 - 1, vl);
                vint32m1_t v0m = __riscv_vle32_v_i32m1(base0, vl);
                vint32m1_t v0r = __riscv_vle32_v_i32m1(base0 + 1, vl);
                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(v0l, v0m, vl);
                vtmp = __riscv_vadd_vv_i32m1(vtmp, v0r, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);

                if (row1) {
                    const int32_t *base1 = (const int32_t *)(row1 + c);
                    vint32m1_t v1l = __riscv_vle32_v_i32m1(base1 - 1, vl);
                    vint32m1_t v1m = __riscv_vle32_v_i32m1(base1, vl);
                    vint32m1_t v1r = __riscv_vle32_v_i32m1(base1 + 1, vl);
                    vtmp = __riscv_vadd_vv_i32m1(v1l, v1m, vl);
                    vtmp = __riscv_vadd_vv_i32m1(vtmp, v1r, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                }

                if (row2) {
                    const int32_t *base2 = (const int32_t *)(row2 + c);
                    vint32m1_t v2l = __riscv_vle32_v_i32m1(base2 - 1, vl);
                    vint32m1_t v2m = __riscv_vle32_v_i32m1(base2, vl);
                    vint32m1_t v2r = __riscv_vle32_v_i32m1(base2 + 1, vl);
                    vtmp = __riscv_vadd_vv_i32m1(v2l, v2m, vl);
                    vtmp = __riscv_vadd_vv_i32m1(vtmp, v2r, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);
                c += (int)vl;
            }
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int bh = (br + block_h <= rows) ? block_h : (rows - br);

        for (int bc = 0; bc < cols; bc += block_w) {
            int bw = (bc + block_w <= cols) ? block_w : (cols - bc);
            int n = bh * bw;
            int *block = output + (ptrdiff_t)br * cols + bc;

            for (int pass = 0; pass < n - 1; ++pass) {
                int active = n - 1 - pass;
                int col = 0;
                int *a = block;

                for (int k = 0; k < active; ++k) {
                    int *b;
                    if (col + 1 < bw) {
                        b = a + 1;
                        col++;
                    } else {
                        b = a + (cols - (bw - 1));
                        col = 0;
                    }

                    if (*a < *b) {
                        int tmp = *a;
                        *a = *b;
                        *b = tmp;
                    }
                    a = b;
                }
            }
        }
    }
}
