/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2636
 * Dataset record id: teacher::codenet_603dadf810b5cc9b_variant_b::grounded_direct_v1
 * sample_id: codenet_603dadf810b5cc9b_variant_b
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
int build_calendar_neighbor_scores(const int month_lengths[12],
                                   const int day_values[12][31],
                                   int start_weekday,
                                   int month_score[12][6][7],
                                   int weekday_flow[7][7]) {
    int m, i, j, d;
    int running_days = 0;
    int local[6][7];
    int normalized_start = start_weekday % 7;

    if (normalized_start < 0) {
        normalized_start += 7;
    }

    for (m = 0; m < 12; ++m) {
        for (i = 0; i < 6; ++i) {
            for (j = 0; j < 7; ++j) {
                month_score[m][i][j] = 0;
            }
        }
    }
    for (i = 0; i < 7; ++i) {
        for (j = 0; j < 7; ++j) {
            weekday_flow[i][j] = 0;
        }
    }

    for (m = 0; m < 12; ++m) {
        int days = month_lengths[m];
        int first_weekday;
        if (days < 0) {
            days = 0;
        }
        if (days > 31) {
            days = 31;
        }

        first_weekday = (normalized_start + running_days) % 7;

        for (i = 0; i < 6; ++i) {
            for (j = 0; j < 7; ++j) {
                local[i][j] = 0;
            }
        }

        for (d = 0; d < days; ++d) {
            int slot = first_weekday + d;
            int row = slot / 7;
            int col = slot % 7;
            int center = day_values[m][d];
            int left = (d > 0) ? day_values[m][d - 1] : center;
            int right = (d + 1 < days) ? day_values[m][d + 1] : center;

            local[row][col] = center * 2 + left + right;

            if (d + 1 < days) {
                int next_col = (col + 1) % 7;
                weekday_flow[col][next_col] += center;
            }
        }

        for (i = 0; i < 6; ++i) {
            for (j = 0; j < 7; ++j) {
                int acc = local[i][j];
                if (i > 0) {
                    acc += local[i - 1][j];
                }
                if (i + 1 < 6) {
                    acc += local[i + 1][j];
                }
                if (j > 0) {
                    acc += local[i][j - 1];
                }
                if (j + 1 < 7) {
                    acc += local[i][j + 1];
                }
                month_score[m][i][j] = acc;
            }
        }

        running_days += days;
    }

    return (normalized_start + running_days) % 7;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_calendar_neighbor_scores(const int month_lengths[12], const int day_values[12][31], int start_weekday, int month_score[12][6][7], int weekday_flow[7][7])
{
    int m, i, j, d;
    int running_days = 0;
    int normalized_start = start_weekday % 7;
    int local_flat[42];

    if (normalized_start < 0) {
        normalized_start += 7;
    }

    {
        int total = 12 * 6 * 7;
        int offset = 0;
        while (offset < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - offset));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(&month_score[0][0][0] + offset), vz, vl);
            offset += (int)vl;
        }
    }

    {
        int total = 7 * 7;
        int offset = 0;
        while (offset < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - offset));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(&weekday_flow[0][0] + offset), vz, vl);
            offset += (int)vl;
        }
    }

    for (m = 0; m < 12; ++m) {
        int days = month_lengths[m];
        int first_weekday;

        if (days < 0) {
            days = 0;
        }
        if (days > 31) {
            days = 31;
        }

        first_weekday = (normalized_start + running_days) % 7;

        {
            int offset = 0;
            while (offset < 42) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(42 - offset));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(local_flat + offset), vz, vl);
                offset += (int)vl;
            }
        }

        for (d = 0; d < days; ++d) {
            int slot = first_weekday + d;
            int col = slot % 7;
            int center = day_values[m][d];
            int left = (d > 0) ? day_values[m][d - 1] : center;
            int right = (d + 1 < days) ? day_values[m][d + 1] : center;

            local_flat[slot] = center * 2 + left + right;

            if (d + 1 < days) {
                int next_col = (col + 1) % 7;
                weekday_flow[col][next_col] += center;
            }
        }

        for (i = 0; i < 6; ++i) {
            {
                int *row_ptr = &local_flat[i * 7];
                int offset = 0;
                while (offset < 7) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(7 - offset));
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + offset), vl);
                    int32_t left_fill = (offset == 0) ? 0 : (int32_t)row_ptr[offset - 1];
                    int32_t right_fill = (offset + (int)vl < 7) ? (int32_t)row_ptr[offset + (int)vl] : 0;
                    vint32m1_t vacc = vcenter;

                    if (i > 0) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(&local_flat[(i - 1) * 7 + offset]), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vup, vl);
                    }
                    if (i + 1 < 6) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(&local_flat[(i + 1) * 7 + offset]), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vdown, vl);
                    }

                    {
                        vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vcenter, left_fill, vl);
                        vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vcenter, right_fill, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(&month_score[m][i][offset]), vacc, vl);
                    offset += (int)vl;
                }
            }
        }

        running_days += days;
    }

    return (normalized_start + running_days) % 7;
}
