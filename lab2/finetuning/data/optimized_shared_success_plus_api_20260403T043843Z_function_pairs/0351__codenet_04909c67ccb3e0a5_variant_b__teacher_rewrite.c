/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0351
 * Dataset record id: teacher::codenet_04909c67ccb3e0a5_variant_b::grounded_direct_v1
 * sample_id: codenet_04909c67ccb3e0a5_variant_b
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
int binomial_neighborhood_filter(const int *src, int rows, int cols, int radius, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0 || radius > 31) {
        return -1;
    }

    int weights[63];
    int kernel_size = radius * 2 + 1;
    weights[0] = 1;
    for (int k = 1; k < kernel_size; ++k) {
        long long v = weights[k - 1];
        v = v * (kernel_size - k) / k;
        weights[k] = (int)v;
    }

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            long long weighted_sum = 0;
            long long weight_sum = 0;

            for (int dy = -radius; dy <= radius; ++dy) {
                int yy = y + dy;
                if (yy < 0 || yy >= rows) {
                    continue;
                }

                int wy = weights[dy + radius];
                const int *row_ptr = src + yy * cols;

                for (int dx = -radius; dx <= radius; ++dx) {
                    int xx = x + dx;
                    if (xx < 0 || xx >= cols) {
                        continue;
                    }

                    int wx = weights[dx + radius];
                    long long w = (long long)wy * (long long)wx;
                    weighted_sum += w * row_ptr[xx];
                    weight_sum += w;
                }
            }

            if (weight_sum == 0) {
                dst[y * cols + x] = src[y * cols + x];
            } else {
                long long rounded = weighted_sum;
                if (rounded >= 0) {
                    rounded += weight_sum / 2;
                } else {
                    rounded -= weight_sum / 2;
                }
                dst[y * cols + x] = (int)(rounded / weight_sum);
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int binomial_neighborhood_filter(const int *src, int rows, int cols, int radius, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0 || radius > 31) {
        return -1;
    }

    if (radius == 0) {
        size_t total = (size_t)rows * (size_t)cols;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - i);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), v, vl);
            i += vl;
        }
        return 0;
    }

    int weights[63];
    int kernel_size = radius * 2 + 1;
    weights[0] = 1;
    for (int k = 1; k < kernel_size; ++k) {
        long long v = weights[k - 1];
        v = v * (kernel_size - k) / k;
        weights[k] = (int)v;
    }

    long long wx_sum[cols];
    for (int x = 0; x < cols; ++x) {
        int dx_start = -radius;
        if (x + dx_start < 0) {
            dx_start = -x;
        }
        int dx_end = radius;
        if (x + dx_end >= cols) {
            dx_end = cols - 1 - x;
        }
        long long s = 0;
        for (int dx = dx_start; dx <= dx_end; ++dx) {
            s += (long long)weights[dx + radius];
        }
        wx_sum[x] = s;
    }

    const int ring_rows = kernel_size;
    long long hbuf[(size_t)ring_rows * (size_t)cols];

    int computed_row = 0;
    for (int y = 0; y < rows; ++y) {
        int need_row = y + radius;
        if (need_row >= rows) {
            need_row = rows - 1;
        }
        while (computed_row <= need_row) {
            const int *row_ptr = src + (ptrdiff_t)computed_row * (ptrdiff_t)cols;
            long long *hout = hbuf + (size_t)(computed_row % ring_rows) * (size_t)cols;

            int x = 0;
            int edge = radius;
            if (edge > cols) {
                edge = cols;
            }
            for (; x < edge; ++x) {
                long long sum = 0;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int xx = x + dx;
                    if ((unsigned)xx >= (unsigned)cols) {
                        continue;
                    }
                    sum += (long long)weights[dx + radius] * (long long)row_ptr[xx];
                }
                hout[x] = sum;
            }

            int x_vec = radius;
            int x_vec_end = cols - radius;
            if (x_vec_end < x_vec) {
                x_vec_end = x_vec;
            }
            while (x_vec < x_vec_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(x_vec_end - x_vec));
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                for (int k = 0; k < kernel_size; ++k) {
                    int dx = k - radius;
                    int w = weights[k];
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + x_vec + dx), vl);
                    vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vsrc, (int32_t)w, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                }

                __riscv_vse64_v_i64m2((int64_t *)(hout + x_vec), vacc, vl);
                x_vec += (int)vl;
            }

            for (x = x_vec_end; x < cols; ++x) {
                long long sum = 0;
                for (int dx = -radius; dx <= radius; ++dx) {
                    int xx = x + dx;
                    if ((unsigned)xx >= (unsigned)cols) {
                        continue;
                    }
                    sum += (long long)weights[dx + radius] * (long long)row_ptr[xx];
                }
                hout[x] = sum;
            }

            ++computed_row;
        }

        int dy_start = -radius;
        if (y + dy_start < 0) {
            dy_start = -y;
        }
        int dy_end = radius;
        if (y + dy_end >= rows) {
            dy_end = rows - 1 - y;
        }

        long long wy_sum = 0;
        for (int dy = dy_start; dy <= dy_end; ++dy) {
            wy_sum += (long long)weights[dy + radius];
        }

        const int *src_row = src + (ptrdiff_t)y * (ptrdiff_t)cols;
        int *dst_row = dst + (ptrdiff_t)y * (ptrdiff_t)cols;

        int x = 0;
        while (x < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - x));
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

            for (int dy = dy_start; dy <= dy_end; ++dy) {
                int yy = y + dy;
                long long wy = (long long)weights[dy + radius];
                const long long *hrow = hbuf + (size_t)(yy % ring_rows) * (size_t)cols + (size_t)x;
                vint64m2_t vrow = __riscv_vle64_v_i64m2((const int64_t *)hrow, vl);
                vint64m2_t vprod = __riscv_vmul_vx_i64m2(vrow, wy, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
            }

            vint64m2_t vwx = __riscv_vle64_v_i64m2((const int64_t *)(wx_sum + x), vl);
            vint64m2_t vwsum = __riscv_vmul_vx_i64m2(vwx, wy_sum, vl);
            vbool32_t m_zero = __riscv_vmseq_vx_i64m2_b32(vwsum, 0, vl);

            vint64m2_t vone = __riscv_vmv_v_x_i64m2(1, vl);
            vint64m2_t vsafe = __riscv_vmerge_vvm_i64m2(vwsum, vone, m_zero, vl);
            vint64m2_t half = __riscv_vsra_vx_i64m2(vsafe, 1, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(vacc, 0, vl);
            vbool32_t m_nonneg = __riscv_vmnot_m_b32(m_neg, vl);
            vint64m2_t half_neg = __riscv_vneg_v_i64m2(half, vl);
            vint64m2_t offset = __riscv_vmerge_vvm_i64m2(half_neg, half, m_nonneg, vl);
            vint64m2_t rounded = __riscv_vadd_vv_i64m2(vacc, offset, vl);

            vint64m2_t vq = __riscv_vdiv_vv_i64m2(rounded, vsafe, vl);
            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vq, 0, vl);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src_row + x), vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vsrc, m_zero, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + x), vout, vl);

            x += (int)vl;
        }
    }

    return 0;
}
