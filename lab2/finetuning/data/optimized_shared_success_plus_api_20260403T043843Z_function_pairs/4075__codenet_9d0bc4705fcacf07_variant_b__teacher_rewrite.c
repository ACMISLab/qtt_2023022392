/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4075
 * Dataset record id: teacher::codenet_9d0bc4705fcacf07_variant_b::grounded_direct_v1
 * sample_id: codenet_9d0bc4705fcacf07_variant_b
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
void digit_weighted_neighborhood_sum(const int *input, int *output, int rows, int cols) {
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int acc = 0;
            int rr = (r > 0) ? (r - 1) : r;
            int rr_end = (r + 1 < rows) ? (r + 1) : r;

            while (rr <= rr_end) {
                int cc = (c > 0) ? (c - 1) : c;
                int cc_end = (c + 1 < cols) ? (c + 1) : c;

                while (cc <= cc_end) {
                    int v = input[rr * cols + cc];
                    long long mag = v < 0 ? -(long long)v : (long long)v;
                    int digits = 1;

                    mag /= 10;
                    while (mag != 0) {
                        digits++;
                        mag /= 10;
                    }

                    acc += v * digits;
                    cc++;
                }
                rr++;
            }

            output[r * cols + c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_weighted_neighborhood_sum(const int *input, int *output, int rows, int cols)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int rr0 = (r > 0) ? (r - 1) : r;
        int rr1 = (r + 1 < rows) ? (r + 1) : r;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                int cc0 = (c > 0) ? (c - 1) : c;
                int cc1 = (c + 1 < cols) ? (c + 1) : c;
                for (int rr = rr0; rr <= rr1; ++rr) {
                    for (int cc = cc0; cc <= cc1; ++cc) {
                        int v = input[rr * cols + cc];
                        long long mag = v < 0 ? -(long long)v : (long long)v;
                        int digits = 1;
                        mag /= 10;
                        while (mag != 0) {
                            ++digits;
                            mag /= 10;
                        }
                        acc += v * digits;
                    }
                }
                output[r * cols + c] = acc;
            }
            continue;
        }

        {
            int c = 0;
            int acc = 0;
            int cc0 = 0;
            int cc1 = 1;
            for (int rr = rr0; rr <= rr1; ++rr) {
                for (int cc = cc0; cc <= cc1; ++cc) {
                    int v = input[rr * cols + cc];
                    long long mag = v < 0 ? -(long long)v : (long long)v;
                    int digits = 1;
                    mag /= 10;
                    while (mag != 0) {
                        ++digits;
                        mag /= 10;
                    }
                    acc += v * digits;
                }
            }
            output[r * cols + c] = acc;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = rr0; rr <= rr1; ++rr) {
                const int *base = input + rr * cols + c;

                vint32m1_t v_left = __riscv_vle32_v_i32m1(base - 1, vl);
                vint32m1_t v_mid = __riscv_vle32_v_i32m1(base, vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(base + 1, vl);

                const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vbool32_t m;

                vint32m1_t vsign_l = __riscv_vsra_vx_i32m1(v_left, 31, vl);
                vint32m1_t vx_xor_l = __riscv_vxor_vv_i32m1(v_left, vsign_l, vl);
                vint32m1_t vabs_l = __riscv_vsub_vv_i32m1(vx_xor_l, vsign_l, vl);
                vuint32m1_t vmag_l = __riscv_vreinterpret_v_i32m1_u32m1(vabs_l);
                vint32m1_t vdig_l = __riscv_vmv_v_x_i32m1(1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 10u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 100u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 1000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 10000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 100000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 1000000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 10000000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 100000000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_l, 1000000000u, vl);
                vdig_l = __riscv_vadd_vv_i32m1(vdig_l, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                vint32m1_t vprod_l = __riscv_vmul_vv_i32m1(v_left, vdig_l, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vprod_l, vl);

                vint32m1_t vsign_m = __riscv_vsra_vx_i32m1(v_mid, 31, vl);
                vint32m1_t vx_xor_m = __riscv_vxor_vv_i32m1(v_mid, vsign_m, vl);
                vint32m1_t vabs_m = __riscv_vsub_vv_i32m1(vx_xor_m, vsign_m, vl);
                vuint32m1_t vmag_m = __riscv_vreinterpret_v_i32m1_u32m1(vabs_m);
                vint32m1_t vdig_m = __riscv_vmv_v_x_i32m1(1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 10u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 100u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 1000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 10000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 100000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 1000000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 10000000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 100000000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_m, 1000000000u, vl);
                vdig_m = __riscv_vadd_vv_i32m1(vdig_m, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                vint32m1_t vprod_m = __riscv_vmul_vv_i32m1(v_mid, vdig_m, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vprod_m, vl);

                vint32m1_t vsign_r = __riscv_vsra_vx_i32m1(v_right, 31, vl);
                vint32m1_t vx_xor_r = __riscv_vxor_vv_i32m1(v_right, vsign_r, vl);
                vint32m1_t vabs_r = __riscv_vsub_vv_i32m1(vx_xor_r, vsign_r, vl);
                vuint32m1_t vmag_r = __riscv_vreinterpret_v_i32m1_u32m1(vabs_r);
                vint32m1_t vdig_r = __riscv_vmv_v_x_i32m1(1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 10u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 100u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 1000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 10000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 100000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 1000000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 10000000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 100000000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag_r, 1000000000u, vl);
                vdig_r = __riscv_vadd_vv_i32m1(vdig_r, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                vint32m1_t vprod_r = __riscv_vmul_vv_i32m1(v_right, vdig_r, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vprod_r, vl);
            }

            __riscv_vse32_v_i32m1(output + r * cols + c, vacc, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int acc = 0;
            int cc0 = cols - 2;
            int cc1 = cols - 1;
            for (int rr = rr0; rr <= rr1; ++rr) {
                for (int cc = cc0; cc <= cc1; ++cc) {
                    int v = input[rr * cols + cc];
                    long long mag = v < 0 ? -(long long)v : (long long)v;
                    int digits = 1;
                    mag /= 10;
                    while (mag != 0) {
                        ++digits;
                        mag /= 10;
                    }
                    acc += v * digits;
                }
            }
            output[r * cols + c_last] = acc;
        }
    }
}
