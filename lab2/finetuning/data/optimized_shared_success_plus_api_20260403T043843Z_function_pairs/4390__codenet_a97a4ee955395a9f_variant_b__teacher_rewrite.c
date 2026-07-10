/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4390
 * Dataset record id: teacher::codenet_a97a4ee955395a9f_variant_b::grounded_direct_v1
 * sample_id: codenet_a97a4ee955395a9f_variant_b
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
void sync_block_stencil_average(const float *input, float *output, int rows, int cols, int row_step, int col_step) {
    if (!input || !output || rows <= 0 || cols <= 0 || row_step <= 0 || col_step <= 0) {
        return;
    }

    int a = row_step;
    int b = col_step;
    while (a != b) {
        while (a < b) {
            a += row_step;
        }
        while (b < a) {
            b += col_step;
        }
    }

    int block = a;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_limit = br + block;
        if (r_limit > rows) {
            r_limit = rows;
        }

        while (bc < cols) {
            int c_limit = bc + block;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int r = br;
            while (r < r_limit) {
                int c = bc;
                while (c < c_limit) {
                    float sum = input[r * cols + c];
                    int count = 1;

                    if (r > 0) {
                        sum += input[(r - 1) * cols + c];
                        count++;
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * cols + c];
                        count++;
                    }
                    if (c > 0) {
                        sum += input[r * cols + (c - 1)];
                        count++;
                    }
                    if (c + 1 < cols) {
                        sum += input[r * cols + (c + 1)];
                        count++;
                    }

                    output[r * cols + c] = sum / (float)count;
                    c++;
                }
                r++;
            }

            bc += block;
        }

        br += block;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sync_block_stencil_average(const float *input, float *output, int rows, int cols, int row_step, int col_step)
{
    if (!input || !output || rows <= 0 || cols <= 0 || row_step <= 0 || col_step <= 0) {
        return;
    }

    if (cols == 1) {
        for (int r = 0; r < rows; ++r) {
            const float *row = input + r * cols;
            float sum = row[0];
            int count = 1;
            if (r > 0) {
                sum += row[-cols];
                count++;
            }
            if (r + 1 < rows) {
                sum += row[cols];
                count++;
            }
            output[r * cols] = sum / (float)count;
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *row = input + r * cols;
        float *outrow = output + r * cols;
        int has_up = (r > 0);
        int has_down = (r + 1 < rows);
        int base_count = 1 + has_up + has_down;

        const float *up_row = row - cols;
        const float *down_row = row + cols;

        {
            float sum = row[0] + row[1];
            int count = base_count + 1;
            if (has_up) {
                sum += up_row[0];
            }
            if (has_down) {
                sum += down_row[0];
            }
            outrow[0] = sum / (float)count;
        }

        if (cols > 2) {
            float inv_count = 1.0f / (float)(base_count + 2);
            int c = 1;
            int c_end = cols - 1;
            while (c < c_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                const float *center_ptr = row + c;

                vfloat32m1_t sumv = __riscv_vle32_v_f32m1(center_ptr, vl);
                if (has_up) {
                    vfloat32m1_t upv = __riscv_vle32_v_f32m1(up_row + c, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, upv, vl);
                }
                if (has_down) {
                    vfloat32m1_t downv = __riscv_vle32_v_f32m1(down_row + c, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, downv, vl);
                }

                vfloat32m1_t leftv = __riscv_vle32_v_f32m1(center_ptr - 1, vl);
                vfloat32m1_t rightv = __riscv_vle32_v_f32m1(center_ptr + 1, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, leftv, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, rightv, vl);

                sumv = __riscv_vfmul_vf_f32m1(sumv, inv_count, vl);
                __riscv_vse32_v_f32m1(outrow + c, sumv, vl);
                c += (int)vl;
            }
        }

        {
            int last = cols - 1;
            float sum = row[last] + row[last - 1];
            int count = base_count + 1;
            if (has_up) {
                sum += up_row[last];
            }
            if (has_down) {
                sum += down_row[last];
            }
            outrow[last] = sum / (float)count;
        }
    }
}
