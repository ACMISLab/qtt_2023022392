/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6520
 * Dataset record id: teacher::codenet_1c4df35d75538df5_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1c4df35d75538df5_variant_b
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
int binomial_blur_matrix(const int *src, int *dst, int rows, int cols, int stride, int radius) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || radius < 0 || radius > 16) {
        return -1;
    }

    int n = radius * 2;
    unsigned long long coeff[33];
    unsigned long long kernel_sum = 0ULL;

    for (int j = 0; j <= n; ++j) {
        int k = j;
        if (k > n / 2) {
            k = n - k;
        }

        unsigned long long c = 1ULL;
        for (int i = 0; i < k; ++i) {
            c *= (unsigned long long)(n - i);
            c /= (unsigned long long)(i + 1);
        }

        coeff[j] = c;
        kernel_sum += c;
    }

    unsigned long long norm = kernel_sum * kernel_sum;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long acc = 0LL;

            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;
                unsigned long long wy = coeff[dy + radius];

                for (int dx = -radius; dx <= radius; ++dx) {
                    int cc = c + dx;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;
                    unsigned long long wx = coeff[dx + radius];
                    unsigned long long w = wy * wx;

                    acc += (long long)src[rr * stride + cc] * (long long)w;
                }
            }

            dst[r * stride + c] = (int)(acc / (long long)norm);
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int binomial_blur_matrix(const int *src, int *dst, int rows, int cols, int stride, int radius)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || radius < 0 || radius > 16) {
        return -1;
    }

    int n = radius * 2;
    unsigned long long coeff[33];
    unsigned long long kernel_sum = 0ULL;

    for (int j = 0; j <= n; ++j) {
        int k = j;
        if (k > n / 2) {
            k = n - k;
        }

        unsigned long long c = 1ULL;
        for (int i = 0; i < k; ++i) {
            c *= (unsigned long long)(n - i);
            c /= (unsigned long long)(i + 1);
        }

        coeff[j] = c;
        kernel_sum += c;
    }

    unsigned long long norm = kernel_sum * kernel_sum;
    long long norm_ll = (long long)norm;

    int interior_start = radius;
    if (interior_start > cols) {
        interior_start = cols;
    }
    int interior_end = cols - radius;
    if (interior_end < interior_start) {
        interior_end = interior_start;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < interior_start; ++c) {
            long long acc = 0LL;
            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;
                unsigned long long wy = coeff[dy + radius];

                for (int dx = -radius; dx <= radius; ++dx) {
                    int cc = c + dx;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;
                    unsigned long long wx = coeff[dx + radius];
                    unsigned long long w = wy * wx;
                    acc += (long long)src[rr * stride + cc] * (long long)w;
                }
            }
            dst[r * stride + c] = (int)(acc / norm_ll);
        }

        int c = interior_start;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0LL, vl);

            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;
                const int *row_ptr = src + rr * stride;
                unsigned long long wy = coeff[dy + radius];

                for (int dx = -radius; dx <= radius; ++dx) {
                    unsigned long long wx = coeff[dx + radius];
                    unsigned long long w = wy * wx;
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(row_ptr + c + dx, vl);
                    vint64m2_t vsrc64 = __riscv_vwcvt_x_x_v_i64m2(vsrc, vl);
                    vint64m2_t vprod = __riscv_vmul_vx_i64m2(vsrc64, (long long)w, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                }
            }

            vint64m2_t vq = __riscv_vdiv_vx_i64m2(vacc, norm_ll, vl);
            vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(vq, vl);
            __riscv_vse32_v_i32m1(dst + r * stride + c, vout, vl);
            c += (int)vl;
        }

        for (int c2 = interior_end; c2 < cols; ++c2) {
            long long acc = 0LL;
            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;
                unsigned long long wy = coeff[dy + radius];

                for (int dx = -radius; dx <= radius; ++dx) {
                    int cc = c2 + dx;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;
                    unsigned long long wx = coeff[dx + radius];
                    unsigned long long w = wy * wx;
                    acc += (long long)src[rr * stride + cc] * (long long)w;
                }
            }
            dst[r * stride + c2] = (int)(acc / norm_ll);
        }
    }

    return 0;
}
