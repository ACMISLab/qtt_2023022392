/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3415
 * Dataset record id: teacher::codenet_818f2c40e566b867_variant_b::grounded_direct_v1
 * sample_id: codenet_818f2c40e566b867_variant_b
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
void blocked_neighborhood_sum(const int *input, int *output, int rows, int cols, int in_stride, int out_stride) {
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : 0;
                    int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
                    int c0 = (c > 0) ? (c - 1) : 0;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = input + rr * in_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                        }
                    }

                    output[r * out_stride + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_sum(const int *input, int *output, int rows, int cols, int in_stride, int out_stride)
{
    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int r0 = (r > 0) ? (r - 1) : 0;
                int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
                int *out_row = output + r * out_stride;

                int interior_start = (bc > 1) ? bc : 1;
                int interior_end = (c_end < (cols - 1)) ? c_end : (cols - 1);

                int c = bc;
                for (; c < interior_start && c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : 0;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = input + rr * in_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                        }
                    }
                    out_row[c] = sum;
                }

                c = interior_start;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int32_t *row_ptr = (const int32_t *)(input + rr * in_stride);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                        vint32m1_t v_mid = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                        vint32m1_t row_sum = __riscv_vadd_vv_i32m1(v_left, v_mid, vl);
                        row_sum = __riscv_vadd_vv_i32m1(row_sum, v_right, vl);
                        acc = __riscv_vadd_vv_i32m1(acc, row_sum, vl);
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(out_row + c), acc, vl);
                    c += (int)vl;
                }

                for (c = (interior_end > bc ? interior_end : bc); c < c_end; ++c) {
                    int c0 = (c > 0) ? (c - 1) : 0;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = input + rr * in_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                        }
                    }
                    out_row[c] = sum;
                }
            }
        }
    }
}
