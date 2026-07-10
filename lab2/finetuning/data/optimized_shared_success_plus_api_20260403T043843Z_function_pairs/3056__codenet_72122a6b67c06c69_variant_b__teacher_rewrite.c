/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3056
 * Dataset record id: teacher::codenet_72122a6b67c06c69_variant_b::grounded_direct_v1
 * sample_id: codenet_72122a6b67c06c69_variant_b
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
void neighborhood_average_3x3(const int *src, int *dst, int rows, int cols) {
    int r, c, dr, dc;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = sum / count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_average_3x3(const int *src, int *dst, int rows, int cols)
{
    int r, c, dr, dc;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows == 1 || cols == 1) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[rr * cols + cc];
                        ++count;
                    }
                }
                dst[r * cols + c] = sum / count;
            }
        }
        return;
    }

    r = 0;
    for (c = 0; c < cols; ++c) {
        int sum = 0;
        int count = 0;
        for (dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += src[rr * cols + cc];
                ++count;
            }
        }
        dst[r * cols + c] = sum / count;
    }

    for (r = 1; r < rows - 1; ++r) {
        c = 0;
        {
            int sum = 0;
            int count = 0;
            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }
            dst[r * cols + c] = sum / count;
        }

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int32_t *row_m1 = (const int32_t *)(src + (r - 1) * cols + c);
            const int32_t *row_0  = (const int32_t *)(src + r * cols + c);
            const int32_t *row_p1 = (const int32_t *)(src + (r + 1) * cols + c);

            vint32m1_t s00 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
            vint32m1_t s01 = __riscv_vle32_v_i32m1(row_m1, vl);
            vint32m1_t s02 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
            vint32m1_t s10 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
            vint32m1_t s11 = __riscv_vle32_v_i32m1(row_0, vl);
            vint32m1_t s12 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
            vint32m1_t s20 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
            vint32m1_t s21 = __riscv_vle32_v_i32m1(row_p1, vl);
            vint32m1_t s22 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s00, s01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s22, vl);

            vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), avg, vl);

            c += (int)vl;
        }

        c = cols - 1;
        {
            int sum = 0;
            int count = 0;
            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }
            dst[r * cols + c] = sum / count;
        }
    }

    r = rows - 1;
    for (c = 0; c < cols; ++c) {
        int sum = 0;
        int count = 0;
        for (dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += src[rr * cols + cc];
                ++count;
            }
        }
        dst[r * cols + c] = sum / count;
    }
}
