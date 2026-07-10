/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5146
 * Dataset record id: teacher::codenet_cb2a2abc6d9b4c80_variant_b::grounded_direct_v1
 * sample_id: codenet_cb2a2abc6d9b4c80_variant_b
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
void compute_calendar_integral(const int month_days[12], const int daily_delta[12][31], int integral[12][31]) {
    for (int m = 0; m < 12; ++m) {
        int valid_days = month_days[m];
        if (valid_days < 0) {
            valid_days = 0;
        } else if (valid_days > 31) {
            valid_days = 31;
        }

        for (int d = 0; d < 31; ++d) {
            int value = (d < valid_days) ? daily_delta[m][d] : 0;
            int left = (d > 0) ? integral[m][d - 1] : 0;
            int up = (m > 0) ? integral[m - 1][d] : 0;
            int up_left = (m > 0 && d > 0) ? integral[m - 1][d - 1] : 0;
            integral[m][d] = value + left + up - up_left;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_calendar_integral(const int month_days[12],
                               const int daily_delta[12][31],
                               int integral[12][31])
{
    for (int m = 0; m < 12; ++m) {
        int valid_days = month_days[m];
        if (valid_days < 0) {
            valid_days = 0;
        } else if (valid_days > 31) {
            valid_days = 31;
        }

        int carry = 0;
        int d = 0;

        while (d < valid_days) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(valid_days - d));
            vint32m1_t vval = __riscv_vle32_v_i32m1(&daily_delta[m][d], vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vdiff;
            if (m == 0) {
                vdiff = vzero;
            } else {
                vint32m1_t vup = __riscv_vle32_v_i32m1(&integral[m - 1][d], vl);
                vint32m1_t vup_left;
                if (d == 0) {
                    vup_left = __riscv_vslideup_vx_i32m1(vzero, vup, 1, vl);
                } else {
                    vup_left = __riscv_vle32_v_i32m1(&integral[m - 1][d - 1], vl);
                }
                vdiff = __riscv_vsub_vv_i32m1(vup, vup_left, vl);
            }

            vint32m1_t vinc = __riscv_vadd_vv_i32m1(vval, vdiff, vl);
            vint32m1_t vsum = vinc;
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vsum, off, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vshift, vl);
            }

            vint32m1_t vout = __riscv_vadd_vx_i32m1(vsum, carry, vl);
            __riscv_vse32_v_i32m1(&integral[m][d], vout, vl);

            carry = integral[m][d + (int)vl - 1];
            d += (int)vl;
        }

        while (d < 31) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(31 - d));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vdiff;
            if (m == 0) {
                vdiff = vzero;
            } else {
                vint32m1_t vup = __riscv_vle32_v_i32m1(&integral[m - 1][d], vl);
                vint32m1_t vup_left;
                if (d == 0) {
                    vup_left = __riscv_vslideup_vx_i32m1(vzero, vup, 1, vl);
                } else {
                    vup_left = __riscv_vle32_v_i32m1(&integral[m - 1][d - 1], vl);
                }
                vdiff = __riscv_vsub_vv_i32m1(vup, vup_left, vl);
            }

            vint32m1_t vsum = vdiff;
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vsum, off, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vshift, vl);
            }

            vint32m1_t vout = __riscv_vadd_vx_i32m1(vsum, carry, vl);
            __riscv_vse32_v_i32m1(&integral[m][d], vout, vl);

            carry = integral[m][d + (int)vl - 1];
            d += (int)vl;
        }
    }
}
