/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4733
 * Dataset record id: teacher::codenet_b809de98e8b10bfc_variant_b::grounded_direct_v1
 * sample_id: codenet_b809de98e8b10bfc_variant_b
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
int calendar_patch_weighted_sum(const int calendar[12][31], int month, int day, int radius) {
    int month_days[13] = {0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (radius < 0 || month < 1 || month > 12) {
        return 0;
    }
    if (day < 1 || day > month_days[month]) {
        return 0;
    }

    int total = 0;
    for (int r = month - radius; r <= month + radius; ++r) {
        if (r < 1 || r > 12) {
            continue;
        }

        int row_dist = r - month;
        if (row_dist < 0) {
            row_dist = -row_dist;
        }
        int row_weight = radius + 1 - row_dist;
        int left = day - radius;
        int right = day + radius;

        if (left < 1) {
            left = 1;
        }
        if (right > month_days[r]) {
            right = month_days[r];
        }

        int c = left;
        while (c <= right) {
            int col_dist = c - day;
            if (col_dist < 0) {
                col_dist = -col_dist;
            }
            int col_weight = radius + 1 - col_dist;
            total += calendar[r - 1][c - 1] * (row_weight + col_weight);
            ++c;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calendar_patch_weighted_sum(const int calendar[12][31], int month, int day, int radius)
{
    int month_days[13] = {0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (radius < 0 || month < 1 || month > 12) {
        return 0;
    }
    if (day < 1 || day > month_days[month]) {
        return 0;
    }

    int total = 0;

    for (int r = month - radius; r <= month + radius; ++r) {
        if (r < 1 || r > 12) {
            continue;
        }

        int row_dist = r - month;
        if (row_dist < 0) {
            row_dist = -row_dist;
        }
        int row_weight = radius + 1 - row_dist;

        int left = day - radius;
        int right = day + radius;
        if (left < 1) {
            left = 1;
        }
        if (right > month_days[r]) {
            right = month_days[r];
        }
        if (left > right) {
            continue;
        }

        const int *row_ptr = &calendar[r - 1][left - 1];
        int cols_remaining = right - left + 1;
        int cur_col = left;

        size_t remaining = (size_t)cols_remaining;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        if (vlmax > remaining) {
            vlmax = remaining;
        }

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining >= vlmax && vlmax != 0) {
            const size_t vl = vlmax;
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);

            vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol_u = __riscv_vadd_vx_u32m1(vidx, (unsigned)cur_col, vl);
            vint32m1_t vcol = __riscv_vreinterpret_v_u32m1_i32m1(vcol_u);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vcol, day, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

            vint32m1_t vcol_weight = __riscv_vrsub_vx_i32m1(vabs, radius + 1, vl);
            vint32m1_t vweight_sum = __riscv_vadd_vx_i32m1(vcol_weight, row_weight, vl);
            vint32m1_t vprod = __riscv_vmul_vv_i32m1(v, vweight_sum, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);

            row_ptr += (int)vl;
            cur_col += (int)vl;
            remaining -= vl;
        }

        if (vlmax != 0) {
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int row_sum = 0;
            __riscv_vse32_v_i32m1(&row_sum, vred, 1);
            total += row_sum;
        }

        while (remaining != 0) {
            int v = *row_ptr;
            int col_dist = cur_col - day;
            if (col_dist < 0) {
                col_dist = -col_dist;
            }
            int col_weight = radius + 1 - col_dist;
            total += v * (row_weight + col_weight);
            row_ptr += 1;
            cur_col += 1;
            remaining -= 1;
        }
    }

    return total;
}
