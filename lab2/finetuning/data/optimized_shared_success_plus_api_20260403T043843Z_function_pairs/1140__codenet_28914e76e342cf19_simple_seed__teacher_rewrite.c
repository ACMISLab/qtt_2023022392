/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1140
 * Dataset record id: teacher::codenet_28914e76e342cf19_simple_seed::grounded_direct_v1
 * sample_id: codenet_28914e76e342cf19_simple_seed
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
int nokori_days(int year, int month, int day, const int *month_prefix, const int *year_days) {
    int result = month_prefix[10] - month_prefix[month - 1] - day + 1;
    for (int y = year + 1; y <= 999; ++y) {
        result += year_days[y];
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int nokori_days(int year, int month, int day, const int *month_prefix, const int *year_days)
{
    int result = month_prefix[10] - month_prefix[month - 1] - day + 1;

    int start = year + 1;
    if (start <= 999) {
        const int32_t *p = (const int32_t *)(year_days + start);
        int remaining = 1000 - start;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        const int vl_i = (int)vl;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        int i = 0;
        for (; i + vl_i <= remaining; i += vl_i) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        int sum = 0;
        for (; i < remaining; ++i) {
            sum += (int)p[i];
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, red, (size_t)1);
        result += sum + (int)tmp;
    }

    return result;
}
