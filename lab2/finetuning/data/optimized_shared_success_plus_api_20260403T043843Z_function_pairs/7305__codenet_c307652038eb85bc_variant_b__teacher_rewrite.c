/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7305
 * Dataset record id: teacher::codenet_c307652038eb85bc_variant_b::grounded_direct_v1
 * sample_id: codenet_c307652038eb85bc_variant_b
 * split: test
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
int count_block_hotspots(const int *matrix, int rows, int cols, int radius, int margin, int *mask) {
    if (matrix == 0 || mask == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        mask[i] = 1;
    }

    int selected = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (mask[idx] == 0) {
                continue;
            }

            int local_sum = 0;
            int local_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += row_ptr[cc];
                    local_count++;
                }
            }

            if (matrix[idx] * local_count >= local_sum + margin) {
                selected++;
                for (int rr = r - radius; rr <= r + radius; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int *mask_row = mask + rr * cols;
                    for (int cc = c - radius; cc <= c + radius; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        mask_row[cc] = 0;
                    }
                }
                mask[idx] = 1;
            } else {
                mask[idx] = 0;
            }
        }
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_hotspots(const int *matrix, int rows, int cols, int radius, int margin, int *mask)
{
    if (matrix == 0 || mask == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int total = rows * cols;
    int init_i = 0;
    while (init_i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - init_i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(mask + init_i), ones, vl);
        init_i += (int)vl;
    }

    int selected = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (mask[idx] == 0) {
                continue;
            }

            int local_sum = 0;
            int local_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += row_ptr[cc];
                    local_count += 1;
                }
            }

            if (matrix[idx] * local_count >= local_sum + margin) {
                selected++;

                int rr0 = r - radius;
                int rr1 = r + radius;
                if (rr0 < 0) rr0 = 0;
                if (rr1 >= rows) rr1 = rows - 1;

                for (int rr = rr0; rr <= rr1; ++rr) {
                    int *mask_row = mask + rr * cols;
                    int cc0 = c - radius;
                    int cc1 = c + radius;
                    if (cc0 < 0) cc0 = 0;
                    if (cc1 >= cols) cc1 = cols - 1;

                    int cc = cc0;
                    while (cc <= cc1) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(cc1 - cc + 1));
                        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(mask_row + cc), zeros, vl);
                        cc += (int)vl;
                    }
                }

                mask[idx] = 1;
            } else {
                mask[idx] = 0;
            }
        }
    }

    return selected;
}
