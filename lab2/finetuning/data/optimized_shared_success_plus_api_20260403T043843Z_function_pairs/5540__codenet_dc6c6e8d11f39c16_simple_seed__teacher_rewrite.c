/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5540
 * Dataset record id: teacher::codenet_dc6c6e8d11f39c16_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc6c6e8d11f39c16_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int accumulate_date_before_month(const int *month_days, int month, int year) {
    int date = 0;
    for (int i = 1; i < month; ++i) {
        date += month_days[i - 1];
    }
    if (year % 3 == 0 && month > 2) {
        date += 1;
    }
    return date;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_date_before_month(const int *month_days, int month, int year)
{
    int date = 0;
    int n = month - 1;

    if (n > 0) {
        size_t len = (size_t)n;
        size_t vl = __riscv_vsetvl_e32m1(len);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (size_t base = 0; base < len; base += vl) {
            size_t remaining = len - base;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vl);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, ((const int32_t *)month_days) + base, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        date = __riscv_vmv_x_s_i32m1_i32(red);
    }

    if ((year % 3) == 0 && month > 2) {
        date += 1;
    }

    return date;
}
