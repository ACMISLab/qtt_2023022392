/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1584
 * Dataset record id: teacher::codenet_388d8895b1eec2ee_variant_a::grounded_direct_v1
 * sample_id: codenet_388d8895b1eec2ee_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int seasonal_stride_score(const int *samples, int n, int month, int day, int stride, int leap_year) {
    int days_in_month[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int cutoff = 0;
    int step = stride > 0 ? stride : 1;

    if (leap_year) {
        days_in_month[1] = 29;
    }

    if (month < 1) {
        month = 1;
    } else if (month > 12) {
        month = 12;
    }

    for (int m = 0; m < month - 1; ++m) {
        cutoff += days_in_month[m];
    }

    if (day < 1) {
        day = 1;
    } else if (day > days_in_month[month - 1]) {
        day = days_in_month[month - 1];
    }

    cutoff += day;
    if (cutoff > n) {
        cutoff = n;
    }

    int score = 0;
    for (int i = 0; i < cutoff; i += step) {
        int v = samples[i];
        if ((i % 7) == 0 || (i % 7) == 6) {
            score += v;
        } else if (v > 0) {
            score += v / 2;
        } else {
            score -= v;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seasonal_stride_score(const int *samples, int n, int month, int day, int stride, int leap_year)
{
    int days_in_month[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int cutoff = 0;
    int step = stride > 0 ? stride : 1;

    if (leap_year) {
        days_in_month[1] = 29;
    }

    if (month < 1) {
        month = 1;
    } else if (month > 12) {
        month = 12;
    }

    for (int m = 0; m < month - 1; ++m) {
        cutoff += days_in_month[m];
    }

    if (day < 1) {
        day = 1;
    } else if (day > days_in_month[month - 1]) {
        day = days_in_month[month - 1];
    }

    cutoff += day;
    if (cutoff > n) {
        cutoff = n;
    }

    if (cutoff <= 0) {
        return 0;
    }

    int count = (cutoff + step - 1) / step;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *base = (const int32_t *)samples;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

    if (step == 1) {
        for (int i = 0; i < cutoff; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cutoff - i));
            vint32m1_t vv = __riscv_vle32_v_i32m1(base + i, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vrem7 = __riscv_vremu_vx_u32m1(vidx, 7u, vl);

            vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(vrem7, 0u, vl);
            vbool32_t m6 = __riscv_vmseq_vx_u32m1_b32(vrem7, 6u, vl);
            vbool32_t m_weekend = __riscv_vmor_mm_b32(m0, m6, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vv, 1, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vv, 0, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vhalf, m_pos, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vv, m_weekend, vl);

            vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vcontrib, vl);
            i += (int)vl;
        }
    } else {
        for (int t = 0; t < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
            vint32m1_t vv = __riscv_vlse32_v_i32m1(
                base + (ptrdiff_t)t * (ptrdiff_t)step, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            vidx = __riscv_vmul_vx_u32m1(vidx, (uint32_t)step, vl);
            vuint32m1_t vrem7 = __riscv_vremu_vx_u32m1(vidx, 7u, vl);

            vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(vrem7, 0u, vl);
            vbool32_t m6 = __riscv_vmseq_vx_u32m1_b32(vrem7, 6u, vl);
            vbool32_t m_weekend = __riscv_vmor_mm_b32(m0, m6, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vv, 1, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vv, 0, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vhalf, m_pos, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vv, m_weekend, vl);

            vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vcontrib, vl);
            t += (int)vl;
        }
    }

    vint32m1_t red =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
