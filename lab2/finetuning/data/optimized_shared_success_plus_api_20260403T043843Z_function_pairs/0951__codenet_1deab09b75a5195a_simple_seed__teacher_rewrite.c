/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0951
 * Dataset record id: teacher::codenet_1deab09b75a5195a_simple_seed::grounded_direct_v1
 * sample_id: codenet_1deab09b75a5195a_simple_seed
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
int solve(const int *a, int n){
    if (n <= 0) return 0;
    int minimum = a[0];
    for (int i = 1; i < n; ++i){
        int v = a[i];
        if (v < minimum) minimum = v;
    }
    return minimum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *a, int n)
{
    if (n <= 0) return 0;
    int32_t minimum = (int32_t)a[0];
    if (n == 1) return (int)minimum;

    int i = 1;
    size_t vl0 = __riscv_vsetvl_e32m1((size_t)(n - i));
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(minimum, vl0);

    for (; (size_t)(n - i) >= vl0; i += (int)vl0) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl0);
        vmin = __riscv_vmin_vv_i32m1(vmin, va, vl0);
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, va, vl);
    }

    vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmin, vl0);
    minimum = __riscv_vmv_x_s_i32m1_i32(red);

    return (int)minimum;
}
