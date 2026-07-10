/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3606
 * Dataset record id: teacher::codenet_8a8200707246c978_variant_b::grounded_direct_v1
 * sample_id: codenet_8a8200707246c978_variant_b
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
void neighborhood_digit_weighted_filter(const int *input, int rows, int cols, int *output) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long weighted_sum = 0;
            int weight_total = 0;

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

                    int v = input[rr * cols + cc];
                    long long mag = (v < 0) ? -(long long)v : (long long)v;
                    long long t = 10;
                    int digits = 1;

                    for (; mag / t > 0; ++digits) {
                        t *= 10;
                    }

                    weighted_sum += (long long)v * digits;
                    weight_total += digits;
                }
            }

            output[r * cols + c] = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_digit_weighted_filter(const int *input, int rows, int cols, int *output)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long weighted_sum = 0;
                int weight_total = 0;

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

                        int v = input[rr * cols + cc];
                        long long mag = (v < 0) ? -(long long)v : (long long)v;
                        long long t = 10;
                        int digits = 1;
                        for (; mag / t > 0; ++digits) {
                            t *= 10;
                        }

                        weighted_sum += (long long)v * digits;
                        weight_total += digits;
                    }
                }

                output[r * cols + c] = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        long long weighted_sum = 0;
        int weight_total = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = input[rr * cols + cc];
                long long mag = (v < 0) ? -(long long)v : (long long)v;
                long long t = 10;
                int digits = 1;
                for (; mag / t > 0; ++digits) {
                    t *= 10;
                }
                weighted_sum += (long long)v * digits;
                weight_total += digits;
            }
        }
        output[c] = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
    }

    for (int c = 0; c < cols; ++c) {
        long long weighted_sum = 0;
        int weight_total = 0;
        int r = rows - 1;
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
                int v = input[rr * cols + cc];
                long long mag = (v < 0) ? -(long long)v : (long long)v;
                long long t = 10;
                int digits = 1;
                for (; mag / t > 0; ++digits) {
                    t *= 10;
                }
                weighted_sum += (long long)v * digits;
                weight_total += digits;
            }
        }
        output[r * cols + c] = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c_edge = 0; c_edge < cols; c_edge += (cols - 1)) {
            long long weighted_sum = 0;
            int weight_total = 0;
            int c = c_edge;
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
                    int v = input[rr * cols + cc];
                    long long mag = (v < 0) ? -(long long)v : (long long)v;
                    long long t = 10;
                    int digits = 1;
                    for (; mag / t > 0; ++digits) {
                        t *= 10;
                    }
                    weighted_sum += (long long)v * digits;
                    weight_total += digits;
                }
            }
            output[r * cols + c] = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
            vint32m1_t vwt = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *rowptr = input + (r + dr) * cols + c;

                const int *src0 = rowptr - 1;
                const int *src1 = rowptr;
                const int *src2 = rowptr + 1;

                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)src0, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)src1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)src2, vl);
                {
                    vint64m2_t vv64 = __riscv_vwadd_vx_i64m2(v0, 0, vl);
                    vint64m2_t vsign = __riscv_vsra_vx_i64m2(vv64, 63, vl);
                    vint64m2_t vabs = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vv64, vsign, vl), vsign, vl);

                    vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m;
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);

                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwmul_vv_i64m2(v0, vdigits, vl), vl);
                    vwt = __riscv_vadd_vv_i32m1(vwt, vdigits, vl);
                }
                {
                    vint64m2_t vv64 = __riscv_vwadd_vx_i64m2(v1, 0, vl);
                    vint64m2_t vsign = __riscv_vsra_vx_i64m2(vv64, 63, vl);
                    vint64m2_t vabs = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vv64, vsign, vl), vsign, vl);

                    vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m;
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);

                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwmul_vv_i64m2(v1, vdigits, vl), vl);
                    vwt = __riscv_vadd_vv_i32m1(vwt, vdigits, vl);
                }
                {
                    vint64m2_t vv64 = __riscv_vwadd_vx_i64m2(v2, 0, vl);
                    vint64m2_t vsign = __riscv_vsra_vx_i64m2(vv64, 63, vl);
                    vint64m2_t vabs = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vv64, vsign, vl), vsign, vl);

                    vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m;
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 9999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 99999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);
                    m = __riscv_vmsgt_vx_i64m2_b32(vabs, 999999999LL, vl);
                    vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vone, 0, m, vl), vl);

                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwmul_vv_i64m2(v2, vdigits, vl), vl);
                    vwt = __riscv_vadd_vv_i32m1(vwt, vdigits, vl);
                }
            }

            vint64m2_t vwt64 = __riscv_vwadd_vx_i64m2(vwt, 0, vl);
            vint64m2_t vq = __riscv_vdiv_vv_i64m2(vsum, vwt64, vl);
            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vq, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + r * cols + c), vout, vl);

            c += (int)vl;
        }
    }
}
