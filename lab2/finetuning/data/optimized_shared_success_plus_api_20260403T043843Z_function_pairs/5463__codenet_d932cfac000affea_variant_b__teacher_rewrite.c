/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5463
 * Dataset record id: teacher::codenet_d932cfac000affea_variant_b::grounded_direct_v1
 * sample_id: codenet_d932cfac000affea_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void neighborhood_carry_transform(const int *src, int rows, int cols, int src_stride,
                                  int *dst, int dst_stride, int base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || base <= 1) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        long long carry = 0;

        while (c < cols) {
            long long sum = carry;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * src_stride + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r * dst_stride + c] = (int)(sum % base);
            carry = sum / base;
            c++;
        }

        int tail = cols;
        while (carry != 0 && tail < dst_stride) {
            dst[r * dst_stride + tail] = (int)(carry % base);
            carry /= base;
            tail++;
        }

        while (tail < dst_stride) {
            dst[r * dst_stride + tail] = 0;
            tail++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_carry_transform(const int *src, int rows, int cols, int src_stride,
                                  int *dst, int dst_stride, int base)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || base <= 1) {
        return;
    }

    const ptrdiff_t src_row_stride_bytes = (ptrdiff_t)src_stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t dst_row_stride_bytes = (ptrdiff_t)dst_stride * (ptrdiff_t)sizeof(int);
    const long long base_ll = (long long)base;

    if (rows == 1) {
        int r = 0;
        long long carry = 0;
        for (int c = 0; c < cols; ++c) {
            long long sum = carry;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *srow = src + (ptrdiff_t)rr * (ptrdiff_t)src_stride;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long long)srow[cc];
                }
            }
            dst[c] = (int)(sum % base_ll);
            carry = sum / base_ll;
        }
        for (int t = cols; t < dst_stride; ++t) {
            if (carry != 0) {
                dst[t] = (int)(carry % base_ll);
                carry /= base_ll;
            } else {
                dst[t] = 0;
            }
        }
        return;
    }

    {
        int r = 0;
        long long carry = 0;
        for (int c = 0; c < cols; ++c) {
            long long sum = carry;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *srow = src + (ptrdiff_t)rr * (ptrdiff_t)src_stride;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long long)srow[cc];
                }
            }
            dst[c] = (int)(sum % base_ll);
            carry = sum / base_ll;
        }
        for (int t = cols; t < dst_stride; ++t) {
            if (carry != 0) {
                dst[t] = (int)(carry % base_ll);
                carry /= base_ll;
            } else {
                dst[t] = 0;
            }
        }
    }

    if (rows > 2) {
        for (int r0 = 1; r0 < rows - 1; ) {
            size_t vl_rows = __riscv_vsetvl_e32m1((size_t)((rows - 1) - r0));
            size_t vl64_init = __riscv_vsetvl_e64m2(vl_rows);
            vint64m2_t vcarry = __riscv_vmv_v_x_i64m2(0, vl64_init);

            const int *top = src + (ptrdiff_t)(r0 - 1) * (ptrdiff_t)src_stride;
            const int *mid = src + (ptrdiff_t)r0 * (ptrdiff_t)src_stride;
            const int *bot = src + (ptrdiff_t)(r0 + 1) * (ptrdiff_t)src_stride;
            int *out_base = dst + (ptrdiff_t)r0 * (ptrdiff_t)dst_stride;

            size_t vl32 = __riscv_vsetvl_e32m1(vl_rows);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl32);

            for (int c = 0; c < cols; ++c) {
                __riscv_vsetvl_e32m1(vl32);
                vint64m2_t vsum = __riscv_vwadd_vx_i64m2(vzero32, 0, vl32);

                if (c > 0) {
                    vint32m1_t v = __riscv_vlse32_v_i32m1(top + (c - 1), src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                    v = __riscv_vlse32_v_i32m1(mid + (c - 1), src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                    v = __riscv_vlse32_v_i32m1(bot + (c - 1), src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                }

                {
                    vint32m1_t v = __riscv_vlse32_v_i32m1(top + c, src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                    v = __riscv_vlse32_v_i32m1(mid + c, src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                    v = __riscv_vlse32_v_i32m1(bot + c, src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                }

                if (c + 1 < cols) {
                    vint32m1_t v = __riscv_vlse32_v_i32m1(top + (c + 1), src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                    v = __riscv_vlse32_v_i32m1(mid + (c + 1), src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                    v = __riscv_vlse32_v_i32m1(bot + (c + 1), src_row_stride_bytes, vl32);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vl32);
                }

                size_t vl64 = __riscv_vsetvl_e64m2(vl32);
                vint64m2_t vtotal = __riscv_vadd_vv_i64m2(vsum, vcarry, vl64);
                vint64m2_t vrem = __riscv_vrem_vx_i64m2(vtotal, base_ll, vl64);
                vcarry = __riscv_vdiv_vx_i64m2(vtotal, base_ll, vl64);

                __riscv_vsetvl_e32m1(vl32);
                vint32m1_t vout = __riscv_vnsra_wx_i32m1(vrem, 0, vl32);
                __riscv_vsse32_v_i32m1(out_base + c, dst_row_stride_bytes, vout, vl32);
            }

            for (int t = cols; t < dst_stride; ++t) {
                size_t vl64 = __riscv_vsetvl_e64m2(vl32);
                vint64m2_t vrem = __riscv_vrem_vx_i64m2(vcarry, base_ll, vl64);
                vcarry = __riscv_vdiv_vx_i64m2(vcarry, base_ll, vl64);

                __riscv_vsetvl_e32m1(vl32);
                vint32m1_t vout = __riscv_vnsra_wx_i32m1(vrem, 0, vl32);
                __riscv_vsse32_v_i32m1(out_base + t, dst_row_stride_bytes, vout, vl32);
            }

            r0 += (int)vl_rows;
        }
    }

    {
        int r = rows - 1;
        long long carry = 0;
        int *out = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;
        for (int c = 0; c < cols; ++c) {
            long long sum = carry;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *srow = src + (ptrdiff_t)rr * (ptrdiff_t)src_stride;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long long)srow[cc];
                }
            }
            out[c] = (int)(sum % base_ll);
            carry = sum / base_ll;
        }
        for (int t = cols; t < dst_stride; ++t) {
            if (carry != 0) {
                out[t] = (int)(carry % base_ll);
                carry /= base_ll;
            } else {
                out[t] = 0;
            }
        }
    }
}
