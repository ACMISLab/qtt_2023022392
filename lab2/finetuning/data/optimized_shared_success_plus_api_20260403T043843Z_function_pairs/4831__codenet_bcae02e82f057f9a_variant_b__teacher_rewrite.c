/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4831
 * Dataset record id: teacher::codenet_bcae02e82f057f9a_variant_b::grounded_direct_v1
 * sample_id: codenet_bcae02e82f057f9a_variant_b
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
void accumulate_calendar_blocks(const int daily_values[12][31], int month_count, int first_weekday, int leap_year, int out_map[12][7]) {
    int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int base[12][7];
    int smooth[12][7];

    if (month_count < 0) {
        month_count = 0;
    } else if (month_count > 12) {
        month_count = 12;
    }

    first_weekday %= 7;
    if (first_weekday < 0) {
        first_weekday += 7;
    }

    if (leap_year) {
        month_days[1] = 29;
    }

    for (int m = 0; m < 12; ++m) {
        for (int w = 0; w < 7; ++w) {
            base[m][w] = 0;
            smooth[m][w] = 0;
        }
    }

    int offset = first_weekday;
    for (int m = 0; m < month_count; ++m) {
        int days = month_days[m];
        for (int d = 0; d < days; ++d) {
            int w = offset + d;
            while (w >= 7) {
                w -= 7;
            }
            base[m][w] += daily_values[m][d];
        }

        offset += days;
        while (offset >= 7) {
            offset -= 7;
        }
    }

    for (int m = 0; m < month_count; ++m) {
        for (int w = 0; w < 7; ++w) {
            int left = (w == 0) ? 6 : (w - 1);
            int right = (w == 6) ? 0 : (w + 1);
            int sum = base[m][w] + base[m][left] + base[m][right];

            if (m > 0) {
                sum += base[m - 1][w];
            }
            if (m + 1 < month_count) {
                sum += base[m + 1][w];
            }

            smooth[m][w] = sum;
        }
    }

    for (int m = 0; m < 12; ++m) {
        for (int w = 0; w < 7; ++w) {
            out_map[m][w] = (m < month_count) ? smooth[m][w] : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_calendar_blocks(const int daily_values[12][31], int month_count, int first_weekday, int leap_year, int out_map[12][7])
{
    int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int base[12][7];
    int lr_buf[7];

    if (month_count < 0) {
        month_count = 0;
    } else if (month_count > 12) {
        month_count = 12;
    }

    first_weekday %= 7;
    if (first_weekday < 0) {
        first_weekday += 7;
    }

    if (leap_year) {
        month_days[1] = 29;
    }

    {
        int total = 12 * 7;
        int idx = 0;
        int32_t *base_ptr = (int32_t *)&base[0][0];
        int32_t *out_ptr = (int32_t *)&out_map[0][0];
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(base_ptr + idx, vz, vl);
            __riscv_vse32_v_i32m1(out_ptr + idx, vz, vl);
            idx += (int)vl;
        }
    }

    {
        int offset = first_weekday;
        for (int m = 0; m < month_count; ++m) {
            int days = month_days[m];
            for (int d = 0; d < days; ++d) {
                int w = offset + d;
                while (w >= 7) {
                    w -= 7;
                }
                base[m][w] += daily_values[m][d];
            }

            offset += days;
            while (offset >= 7) {
                offset -= 7;
            }
        }
    }

    for (int m = 0; m < month_count; ++m) {
        for (int w = 0; w < 7; ++w) {
            int left = (w == 0) ? 6 : (w - 1);
            int right = (w == 6) ? 0 : (w + 1);
            lr_buf[w] = base[m][left] + base[m][right];
        }

        int w = 0;
        while (w < 7) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(7 - w));
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)&base[m][w], vl);
            vint32m1_t vlr = __riscv_vle32_v_i32m1((const int32_t *)&lr_buf[w], vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vlr, vl);

            if (m > 0) {
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)&base[m - 1][w], vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vprev, vl);
            }
            if (m + 1 < month_count) {
                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)&base[m + 1][w], vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vnext, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&out_map[m][w], vsum, vl);
            w += (int)vl;
        }
    }
}
