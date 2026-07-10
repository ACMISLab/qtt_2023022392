/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4463
 * Dataset record id: teacher::codenet_ac1e9c3938dd1519_variant_b::grounded_direct_v1
 * sample_id: codenet_ac1e9c3938dd1519_variant_b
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
int blockwise_gcd_center_scale(const int *src, int *dst, int rows, int cols, int block_h, int block_w) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int reduced_blocks = 0;
    int r0 = 0;
    while (r0 < rows) {
        int r_end = r0 + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int c0 = 0;
        while (c0 < cols) {
            int c_end = c0 + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int g = 0;
            long long sum = 0;
            int count = 0;

            int r = r0;
            while (r < r_end) {
                int base = r * cols;
                int c = c0;
                while (c < c_end) {
                    int v = src[base + c];
                    int av = v < 0 ? -v : v;
                    sum += v;
                    count++;

                    if (av != 0) {
                        if (g == 0) {
                            g = av;
                        } else {
                            int a = g;
                            int b = av;
                            while (b != 0) {
                                int n = a % b;
                                a = b;
                                b = n;
                            }
                            g = a;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) {
                g = 1;
            }
            if (g > 1) {
                reduced_blocks++;
            }

            int mean = (int)(sum / count);

            int r2 = r0;
            while (r2 < r_end) {
                int base2 = r2 * cols;
                int c2 = c0;
                while (c2 < c_end) {
                    int idx = base2 + c2;
                    dst[idx] = src[idx] / g + mean / g;
                    c2++;
                }
                r2++;
            }

            c0 += block_w;
        }

        r0 += block_h;
    }

    return reduced_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_gcd_center_scale(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int reduced_blocks = 0;
    int r0 = 0;
    while (r0 < rows) {
        int r_end = r0 + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        int c0 = 0;
        while (c0 < cols) {
            int c_end = c0 + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int g = 0;
            long long sum = 0;
            int count = 0;

            int r = r0;
            while (r < r_end) {
                int base = r * cols;
                int c = c0;
                while (c < c_end) {
                    int v = src[base + c];
                    int av = v < 0 ? -v : v;
                    sum += v;
                    count++;

                    if (av != 0) {
                        if (g == 0) {
                            g = av;
                        } else {
                            int a = g;
                            int b = av;
                            while (b != 0) {
                                int n = a % b;
                                a = b;
                                b = n;
                            }
                            g = a;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) {
                g = 1;
            }
            if (g > 1) {
                reduced_blocks++;
            }

            {
                int mean = (int)(sum / count);
                int mean_div_g = mean / g;

                int r2 = r0;
                while (r2 < r_end) {
                    int base2 = r2 * cols;
                    int c2 = c0;
                    while (c2 < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c2));
                        int idx = base2 + c2;

                        vint32m1_t v_src =
                            __riscv_vle32_v_i32m1((const int32_t *)(src + idx), vl);
                        vint32m1_t v_q = __riscv_vdiv_vx_i32m1(v_src, g, vl);
                        vint32m1_t v_out = __riscv_vadd_vx_i32m1(v_q, mean_div_g, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst + idx), v_out, vl);

                        c2 += (int)vl;
                    }
                    r2++;
                }
            }

            c0 += block_w;
        }

        r0 += block_h;
    }

    return reduced_blocks;
}
