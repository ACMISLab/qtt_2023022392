/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4310
 * Dataset record id: teacher::codenet_a5303276a305e7a4_variant_b::grounded_direct_v1
 * sample_id: codenet_a5303276a305e7a4_variant_b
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
void accumulate_periodic_neighbors(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = 0;
        }
    }

    for (int step_r = 2; step_r < rows; ++step_r) {
        for (int step_c = 2; step_c < cols; ++step_c) {
            if (src[step_r - 2][step_c - 2] != 1) {
                continue;
            }

            for (int r = step_r * 2 - 2; r < rows; r += step_r) {
                for (int c = step_c * 2 - 2; c < cols; c += step_c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr][cc];
                        }
                    }
                    dst[r][c] += sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_periodic_neighbors(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    for (int step_r = 2; step_r < rows; ++step_r) {
        for (int step_c = 2; step_c < cols; ++step_c) {
            if (src[step_r - 2][step_c - 2] != 1) {
                continue;
            }

            const ptrdiff_t cstride_bytes = (ptrdiff_t)step_c * (ptrdiff_t)sizeof(int);
            const int c_start = step_c * 2 - 2;
            const int max_vec_c = cols - 2;

            for (int r = step_r * 2 - 2; r < rows; r += step_r) {
                const int *row_above = src[r - 1];
                const int *row_mid = src[r];
                const int *row_below = (r + 1 < rows) ? src[r + 1] : (const int *)0;
                int *dst_row = dst[r];

                int c = c_start;
                while (c <= max_vec_c) {
                    const int remaining = ((max_vec_c - c) / step_c) + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t sum = __riscv_vlse32_v_i32m1(row_above + (c - 1), cstride_bytes, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_above + c, cstride_bytes, vl), vl);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_above + (c + 1), cstride_bytes, vl), vl);

                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_mid + (c - 1), cstride_bytes, vl), vl);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_mid + c, cstride_bytes, vl), vl);
                    sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_mid + (c + 1), cstride_bytes, vl), vl);

                    if (row_below) {
                        sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_below + (c - 1), cstride_bytes, vl), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_below + c, cstride_bytes, vl), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, __riscv_vlse32_v_i32m1(row_below + (c + 1), cstride_bytes, vl), vl);
                    }

                    vint32m1_t cur = __riscv_vlse32_v_i32m1(dst_row + c, cstride_bytes, vl);
                    cur = __riscv_vadd_vv_i32m1(cur, sum, vl);
                    __riscv_vsse32_v_i32m1(dst_row + c, cstride_bytes, cur, vl);

                    c += (int)(vl * (size_t)step_c);
                }

                for (; c < cols; c += step_c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            const int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr][cc];
                        }
                    }
                    dst_row[c] += sum;
                }
            }
        }
    }
}
