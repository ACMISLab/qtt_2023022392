/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3051
 * Dataset record id: teacher::codenet_71f34197cdfaa35e_variant_b::grounded_direct_v1
 * sample_id: codenet_71f34197cdfaa35e_variant_b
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
int lcm_block_smooth(const int *src, int rows, int cols, const int *row_period, const int *col_period, int *dst) {
    int r = 0;
    int checksum = 0;

    if (!src || !row_period || !col_period || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int lcm = 0;
            int a = row_period[r];
            int b = col_period[c];

            if (a > 0 && b > 0) {
                int max = (a >= b) ? a : b;
                int min = (a >= b) ? b : a;
                int multiplier = 1;
                while ((max * multiplier) % min != 0) {
                    multiplier++;
                }
                lcm = max * multiplier;
            }

            {
                int radius = (lcm % 2) + 1;
                int rr = r - radius;
                int sum = 0;
                int count = 0;

                while (rr <= r + radius) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - radius;
                        while (cc <= c + radius) {
                            if (cc >= 0 && cc < cols) {
                                sum += src[rr * cols + cc];
                                count++;
                            }
                            cc++;
                        }
                    }
                    rr++;
                }

                {
                    int idx = r * cols + c;
                    int bias = (lcm == 0) ? 0 : (lcm % 5);
                    dst[idx] = (count > 0) ? (sum / count + bias) : src[idx];
                    checksum += dst[idx];
                }
            }

            c++;
        }
        r++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lcm_block_smooth(const int *src, int rows, int cols, const int *row_period,
                     const int *col_period, int *dst)
{
    int r = 0;
    int checksum = 0;

    if (!src || !row_period || !col_period || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int lcm = 0;
            int a = row_period[r];
            int b = col_period[c];

            if (a > 0 && b > 0) {
                int max = (a >= b) ? a : b;
                int min = (a >= b) ? b : a;
                int multiplier = 1;
                while ((max * multiplier) % min != 0) {
                    multiplier++;
                }
                lcm = max * multiplier;
            }

            {
                int radius = (lcm % 2) + 1;
                int rr = r - radius;
                int count = 0;
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (rr <= r + radius) {
                    if (rr >= 0 && rr < rows) {
                        int cc_lo = c - radius;
                        int cc_hi = c + radius;
                        if (cc_lo < 0) {
                            cc_lo = 0;
                        }
                        if (cc_hi >= cols) {
                            cc_hi = cols - 1;
                        }

                        if (cc_lo <= cc_hi) {
                            int len = cc_hi - cc_lo + 1;
                            const int *p = src + rr * cols + cc_lo;
                            int remaining = len;

                            while (remaining > 0) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                                p += (int)vl;
                                remaining -= (int)vl;
                            }

                            count += len;
                        }
                    }
                    rr++;
                }

                int sum = 0;
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                __riscv_vse32_v_i32m1(&sum, vred, 1);

                {
                    int idx = r * cols + c;
                    int bias = (lcm == 0) ? 0 : (lcm % 5);
                    dst[idx] = (count > 0) ? (sum / count + bias) : src[idx];
                    checksum += dst[idx];
                }
            }

            c++;
        }
        r++;
    }

    return checksum;
}
