/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3126
 * Dataset record id: teacher::codenet_76127c419a4e73e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_76127c419a4e73e9_simple_seed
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
int number_of_day(int year, int month, int day, const int *month_days) {
    int days = 0;
    for (int indexYear = year + 1; indexYear < 1000; ++indexYear)
        days += (indexYear % 3 == 0) ? 200 : 195;
    for (int indexMonth = month + 1; indexMonth <= 10; ++indexMonth) {
        days += month_days[indexMonth];
    }
    days += day;
    return days;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int number_of_day(int year, int month, int day, const int *month_days)
{
    int days = 0;

    int indexYear = year + 1;
    if (indexYear < 1000) {
        size_t vlmax64 = __riscv_vsetvlmax_e64m2();
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

        while (indexYear < 1000) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(1000 - indexYear));

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vy = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), (int32_t)indexYear, vl);

            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(__riscv_vrem_vx_i32m1(vy, 3, vl), 0, vl);

            vint32m1_t vdays = __riscv_vmv_v_x_i32m1(195, vl);
            vdays = __riscv_vadd_vx_i32m1_m(m_div, vdays, 5, vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(vdays, vl), vl);
            indexYear += (int)vl;
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64);
        long long year_sum = 0;
        __riscv_vse64_v_i64m1((int64_t *)&year_sum, vred, 1);
        days += (int)year_sum;
    }

    for (int indexMonth = month + 1; indexMonth <= 10; ++indexMonth) {
        days += month_days[indexMonth];
    }

    days += day;
    return days;
}
