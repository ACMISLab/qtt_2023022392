/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6491
 * Dataset record id: teacher::codenet_18e2bc1b9ef51532_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18e2bc1b9ef51532_variant_b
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
void digit_weighted_neighborhood(const int *src, int *dst, int rows, int cols, int stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            if (r == 0 || c == 0 || r + 1 == rows || c + 1 == cols) {
                dst[idx] = src[idx];
                c++;
                continue;
            }

            int rr = r - 1;
            long long weighted_sum = 0;
            int total_weight = 0;

            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    int nidx = rr * stride + cc;
                    int v = src[nidx];
                    long long mag = v;
                    if (mag < 0) {
                        mag = -mag;
                    }

                    int digits = 1;
                    while (mag >= 10) {
                        mag /= 10;
                        digits++;
                    }

                    weighted_sum += (long long)v * (long long)digits;
                    total_weight += digits;
                    cc++;
                }
                rr++;
            }

            dst[idx] = (int)(weighted_sum / total_weight);
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_weighted_neighborhood(const int *src, int *dst, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            const int32_t *srow = (const int32_t *)(src + r * stride);
            int32_t *drow = (int32_t *)(dst + r * stride);
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
                __riscv_vse32_v_i32m1(drow + c, v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    {
        int c = 0;
        const int32_t *srow = (const int32_t *)src;
        int32_t *drow = (int32_t *)dst;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
            __riscv_vse32_v_i32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    {
        int c = 0;
        const int32_t *srow = (const int32_t *)(src + (rows - 1) * stride);
        int32_t *drow = (int32_t *)(dst + (rows - 1) * stride);
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
            __riscv_vse32_v_i32m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int32_t *drow = (int32_t *)(dst + r * stride);
        const int32_t *srow = (const int32_t *)(src + r * stride);
        drow[0] = srow[0];
        drow[cols - 1] = srow[cols - 1];

        const int32_t *top = (const int32_t *)(src + (r - 1) * stride);
        const int32_t *mid = (const int32_t *)(src + r * stride);
        const int32_t *bot = (const int32_t *)(src + (r + 1) * stride);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - c));

            vint32mf2_t v00_32 = __riscv_vle32_v_i32mf2(top + (c - 1), vl);
            vint32mf2_t v01_32 = __riscv_vle32_v_i32mf2(top + c, vl);
            vint32mf2_t v02_32 = __riscv_vle32_v_i32mf2(top + (c + 1), vl);
            vint32mf2_t v10_32 = __riscv_vle32_v_i32mf2(mid + (c - 1), vl);
            vint32mf2_t v11_32 = __riscv_vle32_v_i32mf2(mid + c, vl);
            vint32mf2_t v12_32 = __riscv_vle32_v_i32mf2(mid + (c + 1), vl);
            vint32mf2_t v20_32 = __riscv_vle32_v_i32mf2(bot + (c - 1), vl);
            vint32mf2_t v21_32 = __riscv_vle32_v_i32mf2(bot + c, vl);
            vint32mf2_t v22_32 = __riscv_vle32_v_i32mf2(bot + (c + 1), vl);

            vint64m1_t v00 = __riscv_vsext_vf2_i64m1(v00_32, vl);
            vint64m1_t v01 = __riscv_vsext_vf2_i64m1(v01_32, vl);
            vint64m1_t v02 = __riscv_vsext_vf2_i64m1(v02_32, vl);
            vint64m1_t v10 = __riscv_vsext_vf2_i64m1(v10_32, vl);
            vint64m1_t v11 = __riscv_vsext_vf2_i64m1(v11_32, vl);
            vint64m1_t v12 = __riscv_vsext_vf2_i64m1(v12_32, vl);
            vint64m1_t v20 = __riscv_vsext_vf2_i64m1(v20_32, vl);
            vint64m1_t v21 = __riscv_vsext_vf2_i64m1(v21_32, vl);
            vint64m1_t v22 = __riscv_vsext_vf2_i64m1(v22_32, vl);

            vint64m1_t s00 = __riscv_vsra_vx_i64m1(v00, 63, vl);
            vint64m1_t s01 = __riscv_vsra_vx_i64m1(v01, 63, vl);
            vint64m1_t s02 = __riscv_vsra_vx_i64m1(v02, 63, vl);
            vint64m1_t s10 = __riscv_vsra_vx_i64m1(v10, 63, vl);
            vint64m1_t s11 = __riscv_vsra_vx_i64m1(v11, 63, vl);
            vint64m1_t s12 = __riscv_vsra_vx_i64m1(v12, 63, vl);
            vint64m1_t s20 = __riscv_vsra_vx_i64m1(v20, 63, vl);
            vint64m1_t s21 = __riscv_vsra_vx_i64m1(v21, 63, vl);
            vint64m1_t s22 = __riscv_vsra_vx_i64m1(v22, 63, vl);

            vint64m1_t a00 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v00, s00, vl), s00, vl);
            vint64m1_t a01 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v01, s01, vl), s01, vl);
            vint64m1_t a02 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v02, s02, vl), s02, vl);
            vint64m1_t a10 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v10, s10, vl), s10, vl);
            vint64m1_t a11 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v11, s11, vl), s11, vl);
            vint64m1_t a12 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v12, s12, vl), s12, vl);
            vint64m1_t a20 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v20, s20, vl), s20, vl);
            vint64m1_t a21 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v21, s21, vl), s21, vl);
            vint64m1_t a22 = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(v22, s22, vl), s22, vl);

            vint64m1_t w00 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w01 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w02 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w10 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w11 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w12 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w20 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w21 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t w22 = __riscv_vmv_v_x_i64m1(1, vl);

            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 9, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 99, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 999, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 9999, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 99999, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 999999, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 9999999, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 99999999, vl), w00, 1, vl);
            w00 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a00, 999999999, vl), w00, 1, vl);

            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 9, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 99, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 999, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 9999, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 99999, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 999999, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 9999999, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 99999999, vl), w01, 1, vl);
            w01 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a01, 999999999, vl), w01, 1, vl);

            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 9, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 99, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 999, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 9999, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 99999, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 999999, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 9999999, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 99999999, vl), w02, 1, vl);
            w02 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a02, 999999999, vl), w02, 1, vl);

            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 9, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 99, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 999, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 9999, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 99999, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 999999, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 9999999, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 99999999, vl), w10, 1, vl);
            w10 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a10, 999999999, vl), w10, 1, vl);

            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 9, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 99, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 999, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 9999, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 99999, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 999999, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 9999999, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 99999999, vl), w11, 1, vl);
            w11 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a11, 999999999, vl), w11, 1, vl);

            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 9, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 99, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 999, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 9999, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 99999, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 999999, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 9999999, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 99999999, vl), w12, 1, vl);
            w12 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a12, 999999999, vl), w12, 1, vl);

            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 9, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 99, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 999, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 9999, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 99999, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 999999, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 9999999, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 99999999, vl), w20, 1, vl);
            w20 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a20, 999999999, vl), w20, 1, vl);

            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 9, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 99, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 999, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 9999, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 99999, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 999999, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 9999999, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 99999999, vl), w21, 1, vl);
            w21 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a21, 999999999, vl), w21, 1, vl);

            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 9, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 99, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 999, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 9999, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 99999, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 999999, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 9999999, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 99999999, vl), w22, 1, vl);
            w22 = __riscv_vadd_vx_i64m1_m(__riscv_vmsgt_vx_i64m1_b64(a22, 999999999, vl), w22, 1, vl);

            vint64m1_t weighted_sum = __riscv_vmul_vv_i64m1(v00, w00, vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v01, w01, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v02, w02, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v10, w10, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v11, w11, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v12, w12, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v20, w20, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v21, w21, vl), vl);
            weighted_sum = __riscv_vadd_vv_i64m1(weighted_sum, __riscv_vmul_vv_i64m1(v22, w22, vl), vl);

            vint64m1_t total_weight = __riscv_vadd_vv_i64m1(w00, w01, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w02, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w10, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w11, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w12, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w20, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w21, vl);
            total_weight = __riscv_vadd_vv_i64m1(total_weight, w22, vl);

            vint64m1_t vavg = __riscv_vdiv_vv_i64m1(weighted_sum, total_weight, vl);
            vint32mf2_t vout32 = __riscv_vnsra_wx_i32mf2(vavg, 0, vl);
            __riscv_vse32_v_i32mf2(drow + c, vout32, vl);

            c += (int)vl;
        }
    }
}
