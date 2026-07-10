/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2587
 * Dataset record id: teacher::codenet_5de252cef211eaa8_variant_b::grounded_direct_v1
 * sample_id: codenet_5de252cef211eaa8_variant_b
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
void local_digit_blend(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            long long block_sum = 0;
            int samples = 0;
            int r = r0;
            while (r <= r1) {
                int c = c0;
                while (c <= c1) {
                    block_sum += src[r][c];
                    samples++;
                    c++;
                }
                r++;
            }

            long long n = src[i][j];
            if (n < 0) {
                n = -n;
            }

            int digits = 1;
            if (n > 0) {
                digits = 0;
                while (n > 0) {
                    n /= 10;
                    digits++;
                }
            }

            block_sum += (long long)digits * src[i][j];
            samples += digits;
            dst[i][j] = (int)(block_sum / samples);

            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void local_digit_blend(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int i = 0;
    while (i < rows) {
        if (i == 0 || i + 1 >= rows || cols <= 2) {
            int j = 0;
            while (j < cols) {
                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < rows) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;

                long long block_sum = 0;
                int samples = 0;
                int r = r0;
                while (r <= r1) {
                    int c = c0;
                    while (c <= c1) {
                        block_sum += src[r][c];
                        samples++;
                        c++;
                    }
                    r++;
                }

                long long n = src[i][j];
                if (n < 0) {
                    n = -n;
                }

                int digits = 1;
                if (n > 0) {
                    digits = 0;
                    while (n > 0) {
                        n /= 10;
                        digits++;
                    }
                }

                block_sum += (long long)digits * src[i][j];
                samples += digits;
                dst[i][j] = (int)(block_sum / samples);
                j++;
            }
        } else {
            int j = 0;

            {
                int r0 = i - 1;
                int r1 = i + 1;
                int c0 = 0;
                int c1 = (cols > 1) ? 1 : 0;

                long long block_sum = 0;
                int samples = 0;
                int r = r0;
                while (r <= r1) {
                    int c = c0;
                    while (c <= c1) {
                        block_sum += src[r][c];
                        samples++;
                        c++;
                    }
                    r++;
                }

                long long n = src[i][0];
                if (n < 0) {
                    n = -n;
                }

                int digits = 1;
                if (n > 0) {
                    digits = 0;
                    while (n > 0) {
                        n /= 10;
                        digits++;
                    }
                }

                block_sum += (long long)digits * src[i][0];
                samples += digits;
                dst[i][0] = (int)(block_sum / samples);
            }

            j = 1;
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

                vint32m1_t top_l = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j - 1], vl);
                vint32m1_t top_c = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j], vl);
                vint32m1_t top_r = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j + 1], vl);

                vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j - 1], vl);
                vint32m1_t mid_c = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j], vl);
                vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j + 1], vl);

                vint32m1_t bot_l = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j - 1], vl);
                vint32m1_t bot_c = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j], vl);
                vint32m1_t bot_r = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j + 1], vl);

                vint64m2_t sum64 = __riscv_vwmul_vx_i64m2(top_l, 1, vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(top_c, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(top_r, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(mid_l, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(mid_c, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(mid_r, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(bot_l, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(bot_c, 1, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwmul_vx_i64m2(bot_r, 1, vl), vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(mid_c, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(mid_c, vl);
                vint32m1_t vabs_s = __riscv_vmerge_vvm_i32m1(mid_c, vneg, mneg, vl);
                vuint32m1_t vabs_u = __riscv_vreinterpret_v_i32m1_u32m1(vabs_s);

                vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t mge;
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 10u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 100u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 1000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 10000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 100000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 1000000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 10000000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 100000000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);
                mge = __riscv_vmsgeu_vx_u32m1_b32(vabs_u, 1000000000u, vl);
                vdigits = __riscv_vadd_vx_i32m1_m(mge, vdigits, 1, vl);

                vint64m2_t wprod64 = __riscv_vwmul_vv_i64m2(mid_c, vdigits, vl);
                vint64m2_t block64 = __riscv_vadd_vv_i64m2(sum64, wprod64, vl);
                vint32m1_t samples32 = __riscv_vadd_vx_i32m1(vdigits, 9, vl);
                vint64m2_t samples64 = __riscv_vwmul_vx_i64m2(samples32, 1, vl);
                vint64m2_t q64 = __riscv_vdiv_vv_i64m2(block64, samples64, vl);
                vint32m1_t out_v = __riscv_vnsra_wx_i32m1(q64, 0, vl);

                __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], out_v, vl);

                j += (int)vl;
            }

            {
                int jj = cols - 1;
                int r0 = i - 1;
                int r1 = i + 1;
                int c0 = (jj > 0) ? (jj - 1) : jj;
                int c1 = jj;

                long long block_sum = 0;
                int samples = 0;
                int r = r0;
                while (r <= r1) {
                    int c = c0;
                    while (c <= c1) {
                        block_sum += src[r][c];
                        samples++;
                        c++;
                    }
                    r++;
                }

                long long n = src[i][jj];
                if (n < 0) {
                    n = -n;
                }

                int digits = 1;
                if (n > 0) {
                    digits = 0;
                    while (n > 0) {
                        n /= 10;
                        digits++;
                    }
                }

                block_sum += (long long)digits * src[i][jj];
                samples += digits;
                dst[i][jj] = (int)(block_sum / samples);
            }
        }
        i++;
    }
}
