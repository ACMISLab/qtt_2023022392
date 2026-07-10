/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6622
 * Dataset record id: teacher::codenet_045eec19ec4b56a5_variant_b::grounded_direct_v1
 * sample_id: codenet_045eec19ec4b56a5_variant_b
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
int count_ordered_blocks(const int *matrix, int rows, int cols, int block_size) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return 0;
    }
    if (block_size > rows || block_size > cols) {
        return 0;
    }

    int ans = 0;
    for (int r = 0; r <= rows - block_size; ++r) {
        for (int c = 0; c <= cols - block_size; ++c) {
            int row_ok = 1;
            int prev_row_sum = 0;

            for (int br = 0; br < block_size; ++br) {
                int sum = 0;
                int base = (r + br) * cols + c;
                for (int bc = 0; bc < block_size; ++bc) {
                    sum += matrix[base + bc];
                }
                if (br > 0 && sum <= prev_row_sum) {
                    row_ok = 0;
                    break;
                }
                prev_row_sum = sum;
            }

            if (!row_ok) {
                continue;
            }

            int col_ok = 1;
            int prev_col_sum = 0;
            for (int bc = 0; bc < block_size; ++bc) {
                int sum = 0;
                for (int br = 0; br < block_size; ++br) {
                    sum += matrix[(r + br) * cols + (c + bc)];
                }
                if (bc > 0 && sum <= prev_col_sum) {
                    col_ok = 0;
                    break;
                }
                prev_col_sum = sum;
            }

            if (col_ok) {
                ans++;
            }
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_ordered_blocks(const int *matrix, int rows, int cols, int block_size)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return 0;
    }
    if (block_size > rows || block_size > cols) {
        return 0;
    }

    int ans = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    ptrdiff_t col_byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    for (int r = 0; r <= rows - block_size; ++r) {
        for (int c = 0; c <= cols - block_size; ++c) {
            int row_ok = 1;
            int prev_row_sum = 0;

            for (int br = 0; br < block_size; ++br) {
                int base = (r + br) * cols + c;
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int bc = 0;
                for (; bc + (int)vlmax <= block_size; bc += (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + bc), vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                }
                if (bc < block_size) {
                    size_t vl = (size_t)(block_size - bc);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + bc), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                int sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));

                if (br > 0 && sum <= prev_row_sum) {
                    row_ok = 0;
                    break;
                }
                prev_row_sum = sum;
            }

            if (!row_ok) {
                continue;
            }

            int col_ok = 1;
            int prev_col_sum = 0;
            for (int bc = 0; bc < block_size; ++bc) {
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int br = 0;
                for (; br + (int)vlmax <= block_size; br += (int)vlmax) {
                    const int32_t *basep = (const int32_t *)(matrix + (r + br) * cols + (c + bc));
                    vint32m1_t v = __riscv_vlse32_v_i32m1(basep, col_byte_stride, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                }
                if (br < block_size) {
                    size_t vl = (size_t)(block_size - br);
                    const int32_t *basep = (const int32_t *)(matrix + (r + br) * cols + (c + bc));
                    vint32m1_t v = __riscv_vlse32_v_i32m1(basep, col_byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                int sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
                if (bc > 0 && sum <= prev_col_sum) {
                    col_ok = 0;
                    break;
                }
                prev_col_sum = sum;
            }

            if (col_ok) {
                ans++;
            }
        }
    }

    return ans;
}
