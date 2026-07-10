/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2399
 * Dataset record id: teacher::codenet_570f63ac283188a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_570f63ac283188a9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int date_delta_month_weight(const int dat[2][12], int a_year, int a_month, int c_year, int c_month)
{
    int ans = 0;

    for (; a_month <= 12; a_month++) {
        int leap = ((a_year % 4 == 0 && a_year % 100 != 0) || (a_year % 400 == 0));
        ans -= dat[leap][a_month - 1];
    }
    for (; c_month >= 1; c_month--) {
        int leap = ((c_year % 4 == 0 && c_year % 100 != 0) || (c_year % 400 == 0));
        ans += dat[leap][c_month - 1];
    }
    for (; a_year != c_year; a_year++) {
        int leap = ((a_year % 4 == 0 && a_year % 100 != 0) || (a_year % 400 == 0));
        ans += 365 + leap;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int date_delta_month_weight(const int dat[2][12], int a_year, int a_month, int c_year, int c_month)
{
    int ans = 0;

    if (a_month <= 12) {
        int leap = ((a_year % 4 == 0 && a_year % 100 != 0) || (a_year % 400 == 0));
        const int32_t *base = (const int32_t *)&dat[leap][a_month - 1];
        size_t n = (size_t)(12 - a_month + 1);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = vacc;

        for (size_t i = 0; i < n; i += vlmax) {
            size_t remain = n - i;
            vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, remain, vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(in_range, base + i, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, in_range, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&sum, vsum, vl1);
        ans -= (int)sum;
    }

    if (c_month >= 1) {
        int leap = ((c_year % 4 == 0 && c_year % 100 != 0) || (c_year % 400 == 0));
        const int32_t *base = (const int32_t *)&dat[leap][0];
        size_t n = (size_t)c_month;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = vacc;

        for (size_t i = 0; i < n; i += vlmax) {
            size_t remain = n - i;
            vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, remain, vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(in_range, base + i, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, in_range, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&sum, vsum, vl1);
        ans += (int)sum;
    }

    for (; a_year != c_year; a_year++) {
        int leap = ((a_year % 4 == 0 && a_year % 100 != 0) || (a_year % 400 == 0));
        ans += 365 + leap;
    }

    return ans;
}
