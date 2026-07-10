/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7057
 * Dataset record id: teacher::codenet_bbb396106d23f30d_variant_b::grounded_direct_v1
 * sample_id: codenet_bbb396106d23f30d_variant_b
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
void blocked_stencil_with_carry(const int *input, int *output, int rows, int cols, int block_rows, int block_cols, int norm) {
    int br, bc, r, c;

    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }
    if (norm <= 0) {
        norm = 1;
    }

    for (r = 0; r < rows * cols; ++r) {
        output[r] = 0;
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            int carry = 0;

            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    int sum = input[idx];

                    if (r > 0) {
                        sum += input[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * cols + c];
                    }
                    if (c > 0) {
                        sum += input[r * cols + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        sum += input[r * cols + (c + 1)];
                    }

                    sum += carry;
                    output[idx] = sum / norm;
                    carry = sum % norm;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_stencil_with_carry(const int *input, int *output, int rows, int cols, int block_rows, int block_cols, int norm)
{
    int br, bc, r, c;

    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }
    if (norm <= 0) {
        norm = 1;
    }

    {
        int total = rows * cols;
        int offset = 0;
        while (offset < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - offset));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + offset), vz, vl);
            offset += (int)vl;
        }
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            int carry = 0;

            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    int sum = input[idx];

                    if (r > 0) {
                        sum += input[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * cols + c];
                    }
                    if (c > 0) {
                        sum += input[r * cols + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        sum += input[r * cols + (c + 1)];
                    }

                    sum += carry;
                    output[idx] = sum / norm;
                    carry = sum % norm;
                }
            }
        }
    }
}
