/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2784
 * Dataset record id: teacher::codenet_668f6a36f5268628_simple_seed::grounded_direct_v1
 * sample_id: codenet_668f6a36f5268628_simple_seed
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
int solve(int *arr, int n) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i] + 1;
        arr[i] = v;
        sum += v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int *arr, int n)
{
    if (n <= 0) return 0;

    int32_t *p = (int32_t *)arr;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        v = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = __riscv_vmv_x_s_i32m1_i32(vred);

    return (int)sum;
}
