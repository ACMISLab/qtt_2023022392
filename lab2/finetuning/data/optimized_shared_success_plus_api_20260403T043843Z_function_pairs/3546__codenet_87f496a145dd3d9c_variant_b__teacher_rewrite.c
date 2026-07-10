/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3546
 * Dataset record id: teacher::codenet_87f496a145dd3d9c_variant_b::grounded_direct_v1
 * sample_id: codenet_87f496a145dd3d9c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void distribute_daily_signal_to_week_matrix(const int *month_days, int month_count, int start_weekday, const float *daily_values, float week_matrix[12][7]) {
    int usable_months = month_count < 12 ? month_count : 12;
    int weekday = start_weekday % 7;
    int day_cursor = 0;

    if (weekday < 0) {
        weekday += 7;
    }

    for (int m = 0; m < 12; ++m) {
        for (int w = 0; w < 7; ++w) {
            week_matrix[m][w] = 0.0f;
        }
    }

    for (int m = 0; m < usable_months; ++m) {
        int days = month_days[m];
        if (days < 0) {
            days = 0;
        }

        for (int d = 0; d < days; ++d) {
            int w = (weekday + d) % 7;
            int wl = (w + 6) % 7;
            int wr = (w + 1) % 7;
            float v = daily_values[day_cursor + d];

            week_matrix[m][w] += v;
            week_matrix[m][wl] += 0.25f * v;
            week_matrix[m][wr] += 0.25f * v;
        }

        day_cursor += days;
        weekday = (weekday + days) % 7;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void distribute_daily_signal_to_week_matrix(const int *month_days, int month_count, int start_weekday, const float *daily_values, float week_matrix[12][7]) {
    int usable_months = month_count < 12 ? month_count : 12;
    int weekday = start_weekday % 7;
    int day_cursor = 0;

    if (weekday < 0) {
        weekday += 7;
    }

    {
        float *matrix_ptr = &week_matrix[0][0];
        int total = 12 * 7;
        int offset = 0;
        while (offset < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - offset));
            vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(matrix_ptr + offset, z, vl);
            offset += (int)vl;
        }
    }

    for (int m = 0; m < usable_months; ++m) {
        int days = month_days[m];
        if (days < 0) {
            days = 0;
        }

        const size_t vl7 = __riscv_vsetvl_e32m2(7);
        const vuint32m2_t vid_u = __riscv_vid_v_u32m2(vl7);
        const vint32m2_t vid = __riscv_vreinterpret_v_u32m2_i32m2(vid_u);
        vfloat32m2_t vrow = __riscv_vfmv_v_f_f32m2(0.0f, vl7);

        int wcur = weekday;
        for (int d = 0; d < days; ++d) {
            int w = wcur;
            int wl = (w == 0) ? 6 : (w - 1);
            int wr = (w == 6) ? 0 : (w + 1);
            wcur = w + 1;
            if (wcur == 7) {
                wcur = 0;
            }

            float v = daily_values[day_cursor + d];
            float q = 0.25f * v;

            vrow = __riscv_vfadd_vf_f32m2_m(__riscv_vmseq_vx_i32m2_b16(vid, w, vl7), vrow, v, vl7);
            vrow = __riscv_vfadd_vf_f32m2_m(__riscv_vmseq_vx_i32m2_b16(vid, wl, vl7), vrow, q, vl7);
            vrow = __riscv_vfadd_vf_f32m2_m(__riscv_vmseq_vx_i32m2_b16(vid, wr, vl7), vrow, q, vl7);
        }

        __riscv_vse32_v_f32m2(&week_matrix[m][0], vrow, vl7);

        day_cursor += days;
        weekday = (weekday + days) % 7;
    }
}
