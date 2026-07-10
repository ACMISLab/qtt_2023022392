/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2008
 * Dataset record id: teacher::codenet_48e949fa71ac51ff_variant_b::grounded_direct_v1
 * sample_id: codenet_48e949fa71ac51ff_variant_b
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
int smooth_block_stencil(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    int checksum = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                output[r][c] = input[r][c];
                checksum += output[r][c];
            }
        }
        return checksum;
    }

    for (int r = 0; r < rows; ++r) {
        output[r][0] = input[r][0];
        output[r][cols - 1] = input[r][cols - 1];
    }
    for (int c = 1; c < cols - 1; ++c) {
        output[0][c] = input[0][c];
        output[rows - 1][c] = input[rows - 1][c];
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood =
                input[r - 1][c - 1] + input[r - 1][c] + input[r - 1][c + 1] +
                input[r][c - 1]     + input[r][c]     + input[r][c + 1] +
                input[r + 1][c - 1] + input[r + 1][c] + input[r + 1][c + 1];

            output[r][c] = (neighborhood + 2 * input[r][c]) / 11;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = (br + 2 < rows) ? (br + 2) : rows;
        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = (bc + 2 < cols) ? (bc + 2) : cols;
            int block_sum = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    block_sum += output[r][c];
                }
            }

            checksum += block_sum;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_block_stencil(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    int checksum = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            const int32_t *in_row = (const int32_t *)&input[r][0];
            int32_t *out_row = (int32_t *)&output[r][0];

            int c = 0;
            for (; c + (int)vlmax <= cols; c += (int)vlmax) {
                vint32m1_t v = __riscv_vle32_v_i32m1(in_row + c, vlmax);
                __riscv_vse32_v_i32m1(out_row + c, v, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
            }
            for (; c < cols; ++c) {
                int v = input[r][c];
                output[r][c] = v;
                checksum += v;
            }
        }
    } else {
        {
            const int32_t *in_row = (const int32_t *)&input[0][0];
            int32_t *out_row = (int32_t *)&output[0][0];
            int c = 0;
            for (; c + (int)vlmax <= cols; c += (int)vlmax) {
                vint32m1_t v = __riscv_vle32_v_i32m1(in_row + c, vlmax);
                __riscv_vse32_v_i32m1(out_row + c, v, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
            }
            for (; c < cols; ++c) {
                int v = input[0][c];
                output[0][c] = v;
                checksum += v;
            }
        }

        for (int r = 1; r < rows - 1; ++r) {
            output[r][0] = input[r][0];
            output[r][cols - 1] = input[r][cols - 1];
            checksum += output[r][0] + output[r][cols - 1];

            const int32_t *trow = (const int32_t *)&input[r - 1][0];
            const int32_t *mrow = (const int32_t *)&input[r][0];
            const int32_t *brow = (const int32_t *)&input[r + 1][0];
            int32_t *out_row = (int32_t *)&output[r][0];

            int c = 1;
            for (; c + (int)vlmax <= cols - 1; c += (int)vlmax) {
                vint32m1_t t0 = __riscv_vle32_v_i32m1(trow + c - 1, vlmax);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(trow + c, vlmax);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(trow + c + 1, vlmax);

                vint32m1_t m0 = __riscv_vle32_v_i32m1(mrow + c - 1, vlmax);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(mrow + c, vlmax);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(mrow + c + 1, vlmax);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(brow + c - 1, vlmax);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(brow + c, vlmax);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(brow + c + 1, vlmax);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, t2, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, m0, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, m1, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, m2, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, b0, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, b1, vlmax);
                sum = __riscv_vadd_vv_i32m1(sum, b2, vlmax);

                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vx_i32m1(m1, 2, vlmax), vlmax);

                vint32m1_t out = __riscv_vdiv_vx_i32m1(sum, 11, vlmax);
                __riscv_vse32_v_i32m1(out_row + c, out, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, out, vlmax);
            }

            for (; c < cols - 1; ++c) {
                int neighborhood =
                    input[r - 1][c - 1] + input[r - 1][c] + input[r - 1][c + 1] +
                    input[r][c - 1] + input[r][c] + input[r][c + 1] +
                    input[r + 1][c - 1] + input[r + 1][c] + input[r + 1][c + 1];
                int v = (neighborhood + 2 * input[r][c]) / 11;
                output[r][c] = v;
                checksum += v;
            }
        }

        {
            const int32_t *in_row = (const int32_t *)&input[rows - 1][0];
            int32_t *out_row = (int32_t *)&output[rows - 1][0];
            int c = 0;
            for (; c + (int)vlmax <= cols; c += (int)vlmax) {
                vint32m1_t v = __riscv_vle32_v_i32m1(in_row + c, vlmax);
                __riscv_vse32_v_i32m1(out_row + c, v, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
            }
            for (; c < cols; ++c) {
                int v = input[rows - 1][c];
                output[rows - 1][c] = v;
                checksum += v;
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    checksum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return checksum;
}
