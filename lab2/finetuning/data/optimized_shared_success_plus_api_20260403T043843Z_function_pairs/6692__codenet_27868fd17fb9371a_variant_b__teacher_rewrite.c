/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6692
 * Dataset record id: teacher::codenet_27868fd17fb9371a_variant_b::grounded_direct_v1
 * sample_id: codenet_27868fd17fb9371a_variant_b
 * split: val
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
void blocked_neighborhood_sum(const int *matrix, int *out, int rows, int cols, int block_rows, int block_cols) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;

                for (int c = bc; c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    int sum = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int row_offset = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += matrix[row_offset + cc];
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_sum(const int *matrix, int *out, int rows, int cols, int block_rows, int block_cols)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int out_row = r * cols;

                int interior_begin = (bc > 1) ? bc : 1;
                int interior_end = (c_end < (cols - 1)) ? c_end : (cols - 1);

                int prefix_end = interior_begin;
                if (prefix_end > c_end) {
                    prefix_end = c_end;
                }

                for (int c = bc; c < prefix_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;
                    int sum = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int row_offset = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += matrix[row_offset + cc];
                        }
                    }

                    out[out_row + c] = sum;
                }

                int c = interior_begin;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *base = matrix + rr * cols + c;
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);
                        vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                        vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                    }

                    __riscv_vse32_v_i32m1(out + out_row + c, vsum, vl);
                    c += (int)vl;
                }

                int suffix_start = interior_end;
                if (suffix_start < prefix_end) {
                    suffix_start = prefix_end;
                }

                for (int c2 = suffix_start; c2 < c_end; ++c2) {
                    int c0 = (c2 > 0) ? (c2 - 1) : c2;
                    int c1 = (c2 + 1 < cols) ? (c2 + 1) : c2;
                    int sum = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int row_offset = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += matrix[row_offset + cc];
                        }
                    }

                    out[out_row + c2] = sum;
                }
            }
        }
    }
}
