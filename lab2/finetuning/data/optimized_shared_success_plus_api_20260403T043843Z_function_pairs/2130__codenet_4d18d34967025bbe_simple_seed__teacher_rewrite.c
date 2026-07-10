/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2130
 * Dataset record id: teacher::codenet_4d18d34967025bbe_simple_seed::grounded_direct_v1
 * sample_id: codenet_4d18d34967025bbe_simple_seed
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
int sum_day_prefix(const int *day, int y, int m) {
    int limit = y < m ? y : m;
    int count = 0;
    for (int i = 10; i < limit * 10; ++i) {
        count += day[i];
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_day_prefix(const int *day, int y, int m)
{
    int limit = y < m ? y : m;
    int end = limit * 10;
    int i = 10;
    if (end <= i) return 0;

    int n = end - i;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *p = (const int32_t *)day;

    for (; i + (int)vlmax <= end; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
    }

    if (i < end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vlmax);

    int32_t out0;
    __riscv_vse32_v_i32m1(&out0, red, 1);
    return (int)out0;
}
