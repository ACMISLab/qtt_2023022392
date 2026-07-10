/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5575
 * Dataset record id: teacher::codenet_deff2f31b8903a5d_simple_seed::grounded_direct_v1
 * sample_id: codenet_deff2f31b8903a5d_simple_seed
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
void sum_to_temp(const int *num, int k, int *temp) {
    int ans = 0;
    for (int i = k; i > 0; --i) {
        ans += *(num + i - 1);
    }
    *temp = ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sum_to_temp(const int *num, int k, int *temp)
{
    int32_t sum_scalar = 0;

    if (k > 0) {
        const int32_t *p = (const int32_t *)num;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= k; i += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        if (i < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vres =
            __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        __riscv_vse32_v_i32m1(&sum_scalar, vres, 1);
    }

    *temp = (int)sum_scalar;
}
