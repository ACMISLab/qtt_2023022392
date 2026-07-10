/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5595
 * Dataset record id: teacher::codenet_e12826edc71b5464_simple_seed::grounded_direct_v1
 * sample_id: codenet_e12826edc71b5464_simple_seed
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
int get_days(const int *month_days, int M, int D){
    int sum = D;
    for(int j = 0; j < M - 1; ++j){
        sum += month_days[j];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_days(const int *month_days, int M, int D)
{
    int sum = D;
    int n = M - 1;
    if (n <= 0) {
        return sum;
    }

    const int32_t *p = (const int32_t *)month_days;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vres =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    sum += (int)__riscv_vmv_x_s_i32m1_i32(vres);
    return sum;
}
