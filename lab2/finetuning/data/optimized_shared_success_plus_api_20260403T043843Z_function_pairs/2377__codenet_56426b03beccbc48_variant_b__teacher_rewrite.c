/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2377
 * Dataset record id: teacher::codenet_56426b03beccbc48_variant_b::grounded_direct_v1
 * sample_id: codenet_56426b03beccbc48_variant_b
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
void neighborhood_blend_with_digit_bias(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int a, int b)
{
    long long x = (long long)a + (long long)b;
    if (x < 0) {
        x = -x;
    }

    int digit_len = 1;
    while (x >= 10) {
        x /= 10;
        digit_len++;
    }

    int radius = (digit_len % 2) + 1;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int acc = 0;
            int count = 0;

            int rr = r - radius;
            while (rr <= r + radius) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - radius;
                    while (cc <= c + radius) {
                        if (cc >= 0 && cc < cols) {
                            acc += src[rr][cc];
                            count++;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r][c] = acc / (count > 0 ? count : 1) + digit_len;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_blend_with_digit_bias(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int a, int b)
{
    long long x = (long long)a + (long long)b;
    if (x < 0) {
        x = -x;
    }

    int digit_len = 1;
    while (x >= 10) {
        x /= 10;
        digit_len++;
    }

    int radius = (digit_len % 2) + 1;
    int span = radius * 2 + 1;
    int interior_count = span * span;

    for (int r = 0; r < rows; r++) {
        int vertical_interior = (r >= radius && r + radius < rows);

        if (!vertical_interior || cols <= 2 * radius) {
            for (int c = 0; c < cols; c++) {
                int acc = 0;
                int count = 0;
                for (int rr = r - radius; rr <= r + radius; rr++) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - radius; cc <= c + radius; cc++) {
                            if (cc >= 0 && cc < cols) {
                                acc += src[rr][cc];
                                count++;
                            }
                        }
                    }
                }
                dst[r][c] = acc / (count > 0 ? count : 1) + digit_len;
            }
            continue;
        }

        for (int c = 0; c < radius; c++) {
            int acc = 0;
            int count = 0;
            for (int rr = r - radius; rr <= r + radius; rr++) {
                for (int cc = c - radius; cc <= c + radius; cc++) {
                    if (cc >= 0 && cc < cols) {
                        acc += src[rr][cc];
                        count++;
                    }
                }
            }
            dst[r][c] = acc / count + digit_len;
        }

        int c = radius;
        int c_end = cols - radius;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -radius; dr <= radius; dr++) {
                int rr = r + dr;
                for (int dc = -radius; dc <= radius; dc++) {
                    const int32_t *p = (const int32_t *)&src[rr][c + dc];
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }
            }

            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vacc, interior_count, vl);
            vint32m1_t vbias = __riscv_vadd_vx_i32m1(vavg, digit_len, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vbias, vl);

            c += (int)vl;
        }

        for (; c < cols; c++) {
            int acc = 0;
            int count = 0;
            for (int rr = r - radius; rr <= r + radius; rr++) {
                for (int cc = c - radius; cc <= c + radius; cc++) {
                    if (cc >= 0 && cc < cols) {
                        acc += src[rr][cc];
                        count++;
                    }
                }
            }
            dst[r][c] = acc / count + digit_len;
        }
    }
}
