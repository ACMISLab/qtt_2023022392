/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6289
 * Dataset record id: teacher::codenet_f6505d137de77ddd_simple_seed::whitelist_strict_v1
 * sample_id: codenet_f6505d137de77ddd_simple_seed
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
int accumulate_days(int *arr, int m, int y, int d) {
    int days = 0;
    for (int i = 0; i < m; ++i) {
        int v = arr[i];
        v += (i % 3 == 0) ? 200 : 195;
        v += ((i % 2 == 0) && (y % 3 != 0)) ? 19 : 20;
        arr[i] = v;
        days += v;
    }
    return days + d - 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_days(int *arr, int m, int y, int d)
{
    if (m <= 0) {
        return d - 1;
    }

    int i = 0;
    int y_mod3 = y % 3;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

        int32_t addbuf[vl];
        for (size_t j = 0; j < vl; ++j) {
            int idx = i + (int)j;
            int a1 = (idx % 3 == 0) ? 200 : 195;
            int a2 = (((idx & 1) == 0) && (y_mod3 != 0)) ? 19 : 20;
            addbuf[j] = (int32_t)(a1 + a2);
        }

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)addbuf, vl);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(v, va, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vnew, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vnew, vl);

        i += (int)vl;
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vacc, vlmax);
    int32_t days = 0;
    __riscv_vse32_v_i32m1(&days, vres, 1);
    return (int)days + d - 1;
}
