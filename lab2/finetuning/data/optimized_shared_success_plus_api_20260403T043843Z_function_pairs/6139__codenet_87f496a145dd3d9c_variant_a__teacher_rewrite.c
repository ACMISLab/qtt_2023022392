/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6139
 * Dataset record id: teacher::codenet_87f496a145dd3d9c_variant_a::whitelist_strict_v1
 * sample_id: codenet_87f496a145dd3d9c_variant_a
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
int evaluate_date_stream(const int *month_days, int mm, const int *dates, int n, int stride, int *weekday_hist) {
    if (month_days == 0 || dates == 0 || weekday_hist == 0 || mm <= 0 || n <= 0) {
        return 0;
    }

    for (int w = 0; w < 7; ++w) {
        weekday_hist[w] = 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int base_day = 2;
    for (int i = 1; i < mm; ++i) {
        base_day += month_days[i - 1];
    }

    int score = 0;
    for (int k = 0; k < n; ++k) {
        int dd = *(dates + k * stride);
        int day = (base_day + dd) % 7;
        if (day < 0) {
            day += 7;
        }

        weekday_hist[day] += 1;
        if (day == 0 || day == 6) {
            score += dd;
        } else if ((dd & 1) != 0) {
            score += 1;
        } else {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_date_stream(const int *month_days, int mm, const int *dates, int n, int stride, int *weekday_hist) {
    if (month_days == 0 || dates == 0 || weekday_hist == 0 || mm <= 0 || n <= 0) {
        return 0;
    }

    for (int w = 0; w < 7; ++w) {
        weekday_hist[w] = 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int base_day = 2;
    for (int i = 1; i < mm; ++i) {
        base_day += month_days[i - 1];
    }

    const size_t un = (size_t)n;
    const size_t vl = __riscv_vsetvl_e32m1(un);
    const size_t limit = (un / vl) * vl;

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
    vint32m1_t vscore = vzero;
    vint32m1_t vcnt0 = vzero;
    vint32m1_t vcnt1 = vzero;
    vint32m1_t vcnt2 = vzero;
    vint32m1_t vcnt3 = vzero;
    vint32m1_t vcnt4 = vzero;
    vint32m1_t vcnt5 = vzero;
    vint32m1_t vcnt6 = vzero;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (stride == 1) {
        for (size_t k = 0; k < limit; k += vl) {
            vint32m1_t vdd = __riscv_vle32_v_i32m1((const int32_t *)(dates + k), vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vdd, base_day, vl);
            vint32m1_t vday = __riscv_vrem_vx_i32m1(vsum, 7, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vday, 0, vl);
            vday = __riscv_vmerge_vvm_i32m1(vday, __riscv_vadd_vx_i32m1(vday, 7, vl), mneg, vl);

            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vday, 0, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vday, 1, vl);
            vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vday, 2, vl);
            vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(vday, 3, vl);
            vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(vday, 4, vl);
            vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(vday, 5, vl);
            vbool32_t m6 = __riscv_vmseq_vx_i32m1_b32(vday, 6, vl);

            vcnt0 = __riscv_vadd_vv_i32m1(vcnt0, __riscv_vmerge_vxm_i32m1(vzero, 1, m0, vl), vl);
            vcnt1 = __riscv_vadd_vv_i32m1(vcnt1, __riscv_vmerge_vxm_i32m1(vzero, 1, m1, vl), vl);
            vcnt2 = __riscv_vadd_vv_i32m1(vcnt2, __riscv_vmerge_vxm_i32m1(vzero, 1, m2, vl), vl);
            vcnt3 = __riscv_vadd_vv_i32m1(vcnt3, __riscv_vmerge_vxm_i32m1(vzero, 1, m3, vl), vl);
            vcnt4 = __riscv_vadd_vv_i32m1(vcnt4, __riscv_vmerge_vxm_i32m1(vzero, 1, m4, vl), vl);
            vcnt5 = __riscv_vadd_vv_i32m1(vcnt5, __riscv_vmerge_vxm_i32m1(vzero, 1, m5, vl), vl);
            vcnt6 = __riscv_vadd_vv_i32m1(vcnt6, __riscv_vmerge_vxm_i32m1(vzero, 1, m6, vl), vl);

            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vdd, 1, vl), 0, vl);
            vint32m1_t vbase = __riscv_vmerge_vxm_i32m1(vneg1, 1, modd, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vbase, vdd, m0, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdd, m6, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vcontrib, vl);
        }
    } else {
        for (size_t k = 0; k < limit; k += vl) {
            vint32m1_t vdd =
                __riscv_vlse32_v_i32m1((const int32_t *)(dates + (ptrdiff_t)k * (ptrdiff_t)stride), byte_stride, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vdd, base_day, vl);
            vint32m1_t vday = __riscv_vrem_vx_i32m1(vsum, 7, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vday, 0, vl);
            vday = __riscv_vmerge_vvm_i32m1(vday, __riscv_vadd_vx_i32m1(vday, 7, vl), mneg, vl);

            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vday, 0, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vday, 1, vl);
            vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vday, 2, vl);
            vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(vday, 3, vl);
            vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(vday, 4, vl);
            vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(vday, 5, vl);
            vbool32_t m6 = __riscv_vmseq_vx_i32m1_b32(vday, 6, vl);

            vcnt0 = __riscv_vadd_vv_i32m1(vcnt0, __riscv_vmerge_vxm_i32m1(vzero, 1, m0, vl), vl);
            vcnt1 = __riscv_vadd_vv_i32m1(vcnt1, __riscv_vmerge_vxm_i32m1(vzero, 1, m1, vl), vl);
            vcnt2 = __riscv_vadd_vv_i32m1(vcnt2, __riscv_vmerge_vxm_i32m1(vzero, 1, m2, vl), vl);
            vcnt3 = __riscv_vadd_vv_i32m1(vcnt3, __riscv_vmerge_vxm_i32m1(vzero, 1, m3, vl), vl);
            vcnt4 = __riscv_vadd_vv_i32m1(vcnt4, __riscv_vmerge_vxm_i32m1(vzero, 1, m4, vl), vl);
            vcnt5 = __riscv_vadd_vv_i32m1(vcnt5, __riscv_vmerge_vxm_i32m1(vzero, 1, m5, vl), vl);
            vcnt6 = __riscv_vadd_vv_i32m1(vcnt6, __riscv_vmerge_vxm_i32m1(vzero, 1, m6, vl), vl);

            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vdd, 1, vl), 0, vl);
            vint32m1_t vbase = __riscv_vmerge_vxm_i32m1(vneg1, 1, modd, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vbase, vdd, m0, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdd, m6, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vcontrib, vl);
        }
    }

    int score = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vl));

    weekday_hist[0] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt0, vzero, vl));
    weekday_hist[1] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt1, vzero, vl));
    weekday_hist[2] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt2, vzero, vl));
    weekday_hist[3] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt3, vzero, vl));
    weekday_hist[4] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt4, vzero, vl));
    weekday_hist[5] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt5, vzero, vl));
    weekday_hist[6] = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt6, vzero, vl));

    for (size_t k = limit; k < un; ++k) {
        int dd = dates[(ptrdiff_t)k * (ptrdiff_t)stride];
        int day = (base_day + dd) % 7;
        if (day < 0) {
            day += 7;
        }
        weekday_hist[day] += 1;
        if (day == 0 || day == 6) {
            score += dd;
        } else if ((dd & 1) != 0) {
            score += 1;
        } else {
            score -= 1;
        }
    }

    return score;
}
