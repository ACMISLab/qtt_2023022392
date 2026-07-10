/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4971
 * Dataset record id: teacher::codenet_c2c24d32b6c6c21a_variant_b::grounded_direct_v1
 * sample_id: codenet_c2c24d32b6c6c21a_variant_b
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
int smooth_matrix_blocks(const int *input, int *output, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!input || !output || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    int processed = 0;

    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    int sum = input[idx] * 2;
                    int weight = 2;

                    if (r > 0) {
                        sum += input[(r - 1) * stride + c];
                        weight++;
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * stride + c];
                        weight++;
                    }
                    if (c > 0) {
                        sum += input[r * stride + (c - 1)];
                        weight++;
                    }
                    if (c + 1 < cols) {
                        sum += input[r * stride + (c + 1)];
                        weight++;
                    }

                    output[idx] = sum / weight;
                    processed++;
                    c++;
                }
                r++;
            }

            bc = c_end;
        }

        br = r_end;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_blocks(const int *input, int *output, int rows, int cols, int stride, int block_h, int block_w)
{
    if (!input || !output || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int br = 0;
    int processed = 0;

    while (br < rows) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                const int *row_in = input + r * stride;
                int *row_out = output + r * stride;
                int has_up = (r > 0);
                int has_down = (r + 1 < rows);
                const int *row_up = has_up ? (input + (r - 1) * stride) : (const int *)0;
                const int *row_down = has_down ? (input + (r + 1) * stride) : (const int *)0;
                int weight_interior = 4 + has_up + has_down;

                int c = bc;
                int interior_start = c < 1 ? 1 : c;
                int interior_end = c_end < (cols - 1) ? c_end : (cols - 1);

                while (c < interior_start) {
                    int idx = r * stride + c;
                    int sum = input[idx] * 2;
                    int weight = 2;

                    if (r > 0) {
                        sum += input[(r - 1) * stride + c];
                        weight++;
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * stride + c];
                        weight++;
                    }
                    if (c > 0) {
                        sum += input[r * stride + (c - 1)];
                        weight++;
                    }
                    if (c + 1 < cols) {
                        sum += input[r * stride + (c + 1)];
                        weight++;
                    }

                    output[idx] = sum / weight;
                    processed++;
                    c++;
                }

                int ci = c;
                while (ci < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - ci));

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_in + ci, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vcenter, vl);

                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row_in + (ci - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row_in + (ci + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    if (has_up) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + ci, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (has_down) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + ci, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, weight_interior, vl);
                    __riscv_vse32_v_i32m1(row_out + ci, vout, vl);

                    ci += (int)vl;
                    processed += (int)vl;
                }

                c = ci;
                while (c < c_end) {
                    int idx = r * stride + c;
                    int sum = input[idx] * 2;
                    int weight = 2;

                    if (r > 0) {
                        sum += input[(r - 1) * stride + c];
                        weight++;
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * stride + c];
                        weight++;
                    }
                    if (c > 0) {
                        sum += input[r * stride + (c - 1)];
                        weight++;
                    }
                    if (c + 1 < cols) {
                        sum += input[r * stride + (c + 1)];
                        weight++;
                    }

                    output[idx] = sum / weight;
                    processed++;
                    c++;
                }

                r++;
            }

            bc = c_end;
        }

        br = r_end;
    }

    return processed;
}
