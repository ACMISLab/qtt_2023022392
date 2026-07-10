/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5450
 * Dataset record id: teacher::codenet_d8c9ccd8dabaf49d_variant_b::grounded_direct_v1
 * sample_id: codenet_d8c9ccd8dabaf49d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void neighborhood_power_sum(const int *src, int *dst, int rows, int cols, int exponent) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (exponent < 0) {
        exponent = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[r * cols + c] = 0;
                continue;
            }

            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int row_offset = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int value = src[row_offset + (c + dc)];
                    int powered = 1;
                    for (int k = 0; k < exponent; ++k) {
                        powered *= value;
                    }
                    acc += powered;
                }
            }

            dst[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_power_sum(const int *src, int *dst, int rows, int cols, int exponent)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (exponent < 0) {
        exponent = 0;
    }

    int last_row = rows - 1;
    int last_col = cols - 1;

    for (int c = 0; c < cols; ++c) {
        dst[c] = 0;
        if (last_row != 0) {
            dst[last_row * cols + c] = 0;
        }
    }

    for (int r = 1; r < last_row; ++r) {
        int base = r * cols;
        dst[base] = 0;
        if (last_col != 0) {
            dst[base + last_col] = 0;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    if (exponent == 0) {
        for (int r = 1; r < last_row; ++r) {
            int *dst_row = dst + r * cols;
            int c = 1;
            while (c < last_col) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - c));
                vint32m1_t v = __riscv_vmv_v_x_i32m1(9, vl);
                __riscv_vse32_v_i32m1(dst_row + c, v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    if (exponent == 1) {
        for (int r = 1; r < last_row; ++r) {
            const int *row_m1 = src + (r - 1) * cols;
            const int *row_0 = src + r * cols;
            const int *row_p1 = src + (r + 1) * cols;
            int *dst_row = dst + r * cols;
            int c = 1;

            while (c < last_col) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - c));
                const int *neighbors[9] = {
                    row_m1 + (c - 1), row_m1 + c, row_m1 + (c + 1),
                    row_0 + (c - 1),  row_0 + c,  row_0 + (c + 1),
                    row_p1 + (c - 1), row_p1 + c, row_p1 + (c + 1)
                };

                vint32m1_t acc = __riscv_vle32_v_i32m1(neighbors[0], vl);
                for (int n = 1; n < 9; ++n) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(neighbors[n], vl);
                    acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                }

                __riscv_vse32_v_i32m1(dst_row + c, acc, vl);
                c += (int)vl;
            }
        }
        return;
    }

    for (int r = 1; r < last_row; ++r) {
        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;
        int *dst_row = dst + r * cols;
        int c = 1;

        while (c < last_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - c));
            const int *neighbors[9] = {
                row_m1 + (c - 1), row_m1 + c, row_m1 + (c + 1),
                row_0 + (c - 1),  row_0 + c,  row_0 + (c + 1),
                row_p1 + (c - 1), row_p1 + c, row_p1 + (c + 1)
            };

            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int n = 0; n < 9; ++n) {
                vint32m1_t v = __riscv_vle32_v_i32m1(neighbors[n], vl);
                vint32m1_t vp = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vcur = v;
                for (int exp = exponent; exp > 0; exp >>= 1) {
                    if (exp & 1) {
                        vp = __riscv_vmul_vv_i32m1(vp, vcur, vl);
                    }
                    vcur = __riscv_vmul_vv_i32m1(vcur, vcur, vl);
                }

                acc = __riscv_vadd_vv_i32m1(acc, vp, vl);
            }

            __riscv_vse32_v_i32m1(dst_row + c, acc, vl);
            c += (int)vl;
        }
    }
}
