/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2294
 * Dataset record id: teacher::codenet_53019ab6a4fe9538_simple_seed::grounded_direct_v1
 * sample_id: codenet_53019ab6a4fe9538_simple_seed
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
int update_date_by_month(const int *days_by_parity, int month, int date) {
    for (int i1 = 1; i1 < month; ++i1) {
        date += days_by_parity[i1 & 1];
    }
    return date;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_date_by_month(const int *days_by_parity, int month, int date)
{
    int n = month - 1;
    if (n <= 0) {
        return date;
    }

    int32_t day0 = (int32_t)days_by_parity[0];
    int32_t day1 = (int32_t)days_by_parity[1];

    int odd_count = (n + 1) >> 1;
    int even_count = n >> 1;

    int max_count = odd_count;
    if (even_count > max_count) {
        max_count = even_count;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)max_count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int remaining = odd_count;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vmv_v_x_i32m1(day1, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        remaining -= (int)vl;
    }

    remaining = even_count;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vmv_v_x_i32m1(day0, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        remaining -= (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum;
    __riscv_vse32_v_i32m1(&sum, red, (size_t)1);
    return date + (int)sum;
}
