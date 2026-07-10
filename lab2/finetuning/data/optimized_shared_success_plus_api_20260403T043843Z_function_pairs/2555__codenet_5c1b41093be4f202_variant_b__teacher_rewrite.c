/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2555
 * Dataset record id: teacher::codenet_5c1b41093be4f202_variant_b::grounded_direct_v1
 * sample_id: codenet_5c1b41093be4f202_variant_b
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
void digit_neighborhood_score(int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int top = (r > 0) ? r - 1 : r;
            int bottom = (r + 1 < rows) ? r + 1 : r;
            int left = (c > 0) ? c - 1 : c;
            int right = (c + 1 < cols) ? c + 1 : c;

            int acc = 0;
            int rr = top;
            while (rr <= bottom) {
                int cc = left;
                while (cc <= right) {
                    long long v = in[rr][cc];
                    if (v < 0) {
                        v = -v;
                    }

                    int digits = 1;
                    long long scale = 10;
                    while (v >= scale) {
                        digits++;
                        scale *= 10;
                    }

                    if (rr == r && cc == c) {
                        acc += digits * 2;
                    } else {
                        acc += digits;
                    }
                    cc++;
                }
                rr++;
            }

            out[r][c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_neighborhood_score(int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int digits[rows][cols];

    for (int r = 0; r < rows; ++r) {
        const int *in_row = &in[r][0];
        int *dig_row = &digits[r][0];
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in_row + c), vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vin, 31, vl);
            vint32m1_t vx = __riscv_vxor_vv_i32m1(vin, vsign, vl);
            vint32m1_t vabs_i = __riscv_vsub_vv_i32m1(vx, vsign, vl);
            vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);

            vuint32m1_t vdigits = __riscv_vmv_v_x_u32m1(1U, vl);
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0U, vl);

            vbool32_t m10 = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10U, vl);
            vbool32_t m100 = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100U, vl);
            vbool32_t m1k = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000U, vl);
            vbool32_t m10k = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000U, vl);
            vbool32_t m100k = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000U, vl);
            vbool32_t m1m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000U, vl);
            vbool32_t m10m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000U, vl);
            vbool32_t m100m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000U, vl);
            vbool32_t m1b = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000U, vl);

            vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m10, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m100, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m1k, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m10k, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m100k, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m1m, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m10m, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m100m, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m1b, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

            vint32m1_t vdigits_i = __riscv_vreinterpret_v_u32m1_i32m1(vdigits);
            __riscv_vse32_v_i32m1((int32_t *)(dig_row + c), vdigits_i, vl);
            c += (int)vl;
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int32_t *d0 = (const int32_t *)&digits[r - 1][0];
                const int32_t *d1 = (const int32_t *)&digits[r][0];
                const int32_t *d2 = (const int32_t *)&digits[r + 1][0];

                vint32m1_t s00 = __riscv_vle32_v_i32m1(d0 + (c - 1), vl);
                vint32m1_t s01 = __riscv_vle32_v_i32m1(d0 + c, vl);
                vint32m1_t s02 = __riscv_vle32_v_i32m1(d0 + (c + 1), vl);

                vint32m1_t s10 = __riscv_vle32_v_i32m1(d1 + (c - 1), vl);
                vint32m1_t s11 = __riscv_vle32_v_i32m1(d1 + c, vl);
                vint32m1_t s12 = __riscv_vle32_v_i32m1(d1 + (c + 1), vl);

                vint32m1_t s20 = __riscv_vle32_v_i32m1(d2 + (c - 1), vl);
                vint32m1_t s21 = __riscv_vle32_v_i32m1(d2 + c, vl);
                vint32m1_t s22 = __riscv_vle32_v_i32m1(d2 + (c + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(s00, s01, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s02, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s10, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s11, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s12, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s20, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s21, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s22, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s11, vl);

                __riscv_vse32_v_i32m1((int32_t *)&out[r][c], sum, vl);
                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                continue;
            }

            int top = (r > 0) ? (r - 1) : r;
            int bottom = (r + 1 < rows) ? (r + 1) : r;
            int left = (c > 0) ? (c - 1) : c;
            int right = (c + 1 < cols) ? (c + 1) : c;

            int acc = 0;
            for (int rr = top; rr <= bottom; ++rr) {
                for (int cc = left; cc <= right; ++cc) {
                    int d = digits[rr][cc];
                    acc += d;
                    if (rr == r && cc == c) {
                        acc += d;
                    }
                }
            }
            out[r][c] = acc;
        }
    }
}
