/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3140
 * Dataset record id: teacher::codenet_76fc30baaafaf6a6_variant_b::grounded_direct_v1
 * sample_id: codenet_76fc30baaafaf6a6_variant_b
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
void matrix_digit_weighted_smooth(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long weighted_sum = 0;
            int digit_weight_sum = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = src[rr][cc];
                            unsigned int mag = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

                            int digits = 1;
                            while (mag >= 10u) {
                                mag /= 10u;
                                digits++;
                            }

                            weighted_sum += (long long)v * (long long)digits;
                            digit_weight_sum += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r][c] = (digit_weight_sum > 0) ? (int)(weighted_sum / digit_weight_sum) : src[r][c];
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_digit_weighted_smooth(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        if (r <= 0 || r >= rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                long long weighted_sum = 0;
                int digit_weight_sum = 0;

                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc >= 0 && cc < cols) {
                                int v = src[rr][cc];
                                unsigned int mag =
                                    (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

                                int digits = 1;
                                while (mag >= 10u) {
                                    mag /= 10u;
                                    digits++;
                                }

                                weighted_sum += (long long)v * (long long)digits;
                                digit_weight_sum += digits;
                            }
                        }
                    }
                }

                dst[r][c] =
                    (digit_weight_sum > 0) ? (int)(weighted_sum / (long long)digit_weight_sum) : src[r][c];
            }
            continue;
        }

        {
            int c = 0;
            long long weighted_sum = 0;
            int digit_weight_sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc >= 0 && cc < cols) {
                        int v = src[rr][cc];
                        unsigned int mag =
                            (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

                        int digits = 1;
                        while (mag >= 10u) {
                            mag /= 10u;
                            digits++;
                        }

                        weighted_sum += (long long)v * (long long)digits;
                        digit_weight_sum += digits;
                    }
                }
            }
            dst[r][c] =
                (digit_weight_sum > 0) ? (int)(weighted_sum / (long long)digit_weight_sum) : src[r][c];
        }

        const int *rowm1 = src[r - 1];
        const int *row0 = src[r];
        const int *rowp1 = src[r + 1];

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint64m2_t v_weight = __riscv_vmv_v_x_i64m2(0, vl);
            vint32m1_t v_dsum = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + (c - 1)), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + (c + 1)), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (c - 1)), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (c + 1)), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }

            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + (c - 1)), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + (c + 1)), vl);
                vint32m1_t s = __riscv_vsra_vx_i32m1(v, 31, vl);
                vint32m1_t a = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, s, vl), s, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(a);
                vint32m1_t d = __riscv_vmv_v_x_i32m1(1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl), d, 1, vl);
                d = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl), d, 1, vl);
                v_weight = __riscv_vadd_vv_i64m2(v_weight, __riscv_vwmul_vv_i64m2(v, d, vl), vl);
                v_dsum = __riscv_vadd_vv_i32m1(v_dsum, d, vl);
            }

            vint64m2_t v_dsum64 = __riscv_vsext_vf2_i64m2(v_dsum, vl);
            vint64m2_t q64 = __riscv_vdiv_vv_i64m2(v_weight, v_dsum64, vl);
            vint32m1_t v_out = __riscv_vnsra_wx_i32m1(q64, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst[r] + c), v_out, vl);
            c += (int)vl;
        }

        {
            int c = cols - 1;
            long long weighted_sum = 0;
            int digit_weight_sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc >= 0 && cc < cols) {
                        int v = src[rr][cc];
                        unsigned int mag =
                            (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

                        int digits = 1;
                        while (mag >= 10u) {
                            mag /= 10u;
                            digits++;
                        }

                        weighted_sum += (long long)v * (long long)digits;
                        digit_weight_sum += digits;
                    }
                }
            }
            dst[r][c] =
                (digit_weight_sum > 0) ? (int)(weighted_sum / (long long)digit_weight_sum) : src[r][c];
        }
    }
}
