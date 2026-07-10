/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2611
 * Dataset record id: teacher::codenet_5ef71bcc5d2de8fc_variant_b::grounded_direct_v1
 * sample_id: codenet_5ef71bcc5d2de8fc_variant_b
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
void neighborhood_digit_weight_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int samples = 0;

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
                    sum += input[rr][cc];
                    ++samples;
                }
            }

            int v = input[r][c];
            unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            int digits = 1;
            for (; u >= 10U; u /= 10U) {
                ++digits;
            }

            output[r][c] = (sum / samples) * digits;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_digit_weight_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int samples = 0;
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
                        sum += input[rr][cc];
                        ++samples;
                    }
                }

                int v = input[r][c];
                unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                int digits = 1;
                for (; u >= 10U; u /= 10U) {
                    ++digits;
                }

                output[r][c] = (sum / samples) * digits;
            }
        }
        return;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int samples = 0;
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
                    sum += input[rr][cc];
                    ++samples;
                }
            }

            int v = input[r][c];
            unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            int digits = 1;
            for (; u >= 10U; u /= 10U) {
                ++digits;
            }

            output[r][c] = (sum / samples) * digits;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int sum = 0;
            int samples = 0;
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
                    sum += input[rr][cc];
                    ++samples;
                }
            }

            int v = input[r][c];
            unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            int digits = 1;
            for (; u >= 10U; u /= 10U) {
                ++digits;
            }

            output[r][c] = (sum / samples) * digits;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c - 1], vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c], vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c + 1], vl);
            vint32m1_t t3 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c - 1], vl);
            vint32m1_t t4 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
            vint32m1_t t5 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c + 1], vl);
            vint32m1_t t6 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c - 1], vl);
            vint32m1_t t7 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c], vl);
            vint32m1_t t8 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c + 1], vl);

            acc = __riscv_vadd_vv_i32m1(acc, t0, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t1, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t2, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t3, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t4, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t5, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t6, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t7, vl);
            acc = __riscv_vadd_vv_i32m1(acc, t8, vl);

            const vint32m1_t avg = __riscv_vdiv_vx_i32m1(acc, 9, vl);

            const vint32m1_t sign = __riscv_vsra_vx_i32m1(t4, 31, vl);
            const vint32m1_t xored = __riscv_vxor_vv_i32m1(t4, sign, vl);
            const vint32m1_t abs_i = __riscv_vsub_vv_i32m1(xored, sign, vl);
            const vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
            digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

            const vint32m1_t out_v = __riscv_vmul_vv_i32m1(avg, digits, vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], out_v, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int sum = 0;
            int samples = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += input[rr][cc];
                    ++samples;
                }
            }

            int v = input[r][c_last];
            unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            int digits = 1;
            for (; u >= 10U; u /= 10U) {
                ++digits;
            }

            output[r][c_last] = (sum / samples) * digits;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int samples = 0;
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
                    sum += input[rr][cc];
                    ++samples;
                }
            }

            int v = input[r][c];
            unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            int digits = 1;
            for (; u >= 10U; u /= 10U) {
                ++digits;
            }

            output[r][c] = (sum / samples) * digits;
        }
    }
}
