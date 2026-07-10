/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5112
 * Dataset record id: teacher::codenet_c8c3ada83c0281c4_variant_b::grounded_direct_v1
 * sample_id: codenet_c8c3ada83c0281c4_variant_b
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
void block_neighborhood_average(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = rows; r-- > 0;) {
        int base = r * stride;
        for (int c = cols; c-- > 0;) {
            dst[base + c] = 0;
        }
    }

    for (int rb = 0; rb < rows; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    int sum = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if ((unsigned)rr >= (unsigned)rows) {
                            continue;
                        }
                        int row_off = rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if ((unsigned)cc >= (unsigned)cols) {
                                continue;
                            }
                            sum += src[row_off + cc];
                            ++cnt;
                        }
                    }
                    dst[r * stride + c] = sum / cnt;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_average(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * stride;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(drow + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * stride;

        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cnt = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    const int *srow = src + rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        sum += srow[cc];
                        ++cnt;
                    }
                }
                drow[c] = sum / cnt;
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int *srow = src + rr * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    sum += srow[cc];
                    ++cnt;
                }
            }
            drow[c] = sum / cnt;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *top = src + (r - 1) * stride + (c - 1);
            const int *mid = src + r * stride + (c - 1);
            const int *bot = src + (r + 1) * stride + (c - 1);

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + 1, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + 2, vl);
            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + 1, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + 2, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + 2, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, t2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, m0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, m1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, m2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);

            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
            __riscv_vse32_v_i32m1(drow + c, vavg, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int *srow = src + rr * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    sum += srow[cc];
                    ++cnt;
                }
            }
            drow[c] = sum / cnt;
        }
    }
}
