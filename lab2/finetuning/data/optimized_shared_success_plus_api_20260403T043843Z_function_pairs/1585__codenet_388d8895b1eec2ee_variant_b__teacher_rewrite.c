/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1585
 * Dataset record id: teacher::codenet_388d8895b1eec2ee_variant_b::grounded_direct_v1
 * sample_id: codenet_388d8895b1eec2ee_variant_b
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
void calendar_block_smooth(const int src[12][31], int dst[12][31], int month_radius, int day_radius)
{
    int day_num[12] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

    if (month_radius < 0) month_radius = 0;
    if (day_radius < 0) day_radius = 0;

    for (int m = 0; m < 12; ++m) {
        for (int d = 0; d < 31; ++d) {
            if (d >= day_num[m]) {
                dst[m][d] = 0;
                continue;
            }

            int weighted_sum = 0;
            int weight_total = 0;

            int m_begin = m - month_radius;
            int m_end = m + month_radius;
            if (m_begin < 0) m_begin = 0;
            if (m_end > 11) m_end = 11;

            for (int mm = m_begin; mm <= m_end; ++mm) {
                int d_begin = d - day_radius;
                int d_end = d + day_radius;
                if (d_begin < 0) d_begin = 0;
                if (d_end >= day_num[mm]) d_end = day_num[mm] - 1;

                for (int dd = d_begin; dd <= d_end; ++dd) {
                    int md = mm - m;
                    int ddiff = dd - d;
                    if (md < 0) md = -md;
                    if (ddiff < 0) ddiff = -ddiff;

                    int w_month = month_radius - md + 1;
                    int w_day = day_radius - ddiff + 1;
                    int w = w_month * w_day;
                    if (w < 1) w = 1;

                    weighted_sum += src[mm][dd] * w;
                    weight_total += w;
                }
            }

            dst[m][d] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calendar_block_smooth(const int src[12][31], int dst[12][31], int month_radius, int day_radius)
{
    int day_num[12] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

    if (month_radius < 0) month_radius = 0;
    if (day_radius < 0) day_radius = 0;

    int32_t day_sum[12][31];
    int32_t day_wt[12][31];

    for (int mm = 0; mm < 12; ++mm) {
        int n = day_num[mm];
        for (int d = 0; d < 31; ++d) {
            if (d >= n) {
                day_sum[mm][d] = 0;
                day_wt[mm][d] = 0;
                continue;
            }
            int d_begin = d - day_radius;
            int d_end = d + day_radius;
            if (d_begin < 0) d_begin = 0;
            if (d_end >= n) d_end = n - 1;

            int64_t sum = 0;
            int64_t wt = 0;
            for (int dd = d_begin; dd <= d_end; ++dd) {
                int ddiff = dd - d;
                if (ddiff < 0) ddiff = -ddiff;
                int w_day = day_radius - ddiff + 1;
                if (w_day < 1) w_day = 1;
                sum += (int64_t)src[mm][dd] * (int64_t)w_day;
                wt += (int64_t)w_day;
            }

            day_sum[mm][d] = (int32_t)sum;
            day_wt[mm][d] = (int32_t)wt;
        }
    }

    for (int m = 0; m < 12; ++m) {
        int n_m = day_num[m];
        int32_t *dst_row = (int32_t *)&dst[m][0];

        int m_begin = m - month_radius;
        int m_end = m + month_radius;
        if (m_begin < 0) m_begin = 0;
        if (m_end > 11) m_end = 11;

        int off = 0;
        while (off < 31) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(31 - off));
            vint32m1_t vnum_acc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vden_acc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int mm = m_begin; mm <= m_end; ++mm) {
                int md = mm - m;
                if (md < 0) md = -md;
                int w_month = month_radius - md + 1;
                if (w_month < 1) w_month = 1;
                int32_t w_month32 = (int32_t)w_month;

                vint32m1_t v_num = __riscv_vle32_v_i32m1((const int32_t *)&day_sum[mm][off], vl);
                vint32m1_t v_den = __riscv_vle32_v_i32m1((const int32_t *)&day_wt[mm][off], vl);

                vnum_acc = __riscv_vadd_vv_i32m1(vnum_acc, __riscv_vmul_vx_i32m1(v_num, w_month32, vl), vl);
                vden_acc = __riscv_vadd_vv_i32m1(vden_acc, __riscv_vmul_vx_i32m1(v_den, w_month32, vl), vl);
            }

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vday = __riscv_vadd_vx_u32m1(vid, (uint32_t)off, vl);
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vday, (uint32_t)n_m, vl);
            vbool32_t m_den_pos = __riscv_vmsgt_vx_i32m1_b32(vden_acc, 0, vl);
            vbool32_t m_store = __riscv_vmand_mm_b32(m_valid, m_den_pos, vl);

            vint32m1_t vden_safe =
                __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(1, vl), vden_acc, m_den_pos, vl);
            vint32m1_t vquot = __riscv_vdiv_vv_i32m1(vnum_acc, vden_safe, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vquot, 0, __riscv_vmnot_m_b32(m_store, vl), vl);
            __riscv_vse32_v_i32m1(dst_row + off, vout, vl);

            off += (int)vl;
        }
    }
}
