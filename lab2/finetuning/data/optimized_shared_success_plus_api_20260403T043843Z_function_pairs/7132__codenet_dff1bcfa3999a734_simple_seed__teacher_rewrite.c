/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7132
 * Dataset record id: teacher::codenet_dff1bcfa3999a734_simple_seed::grounded_direct_v1
 * sample_id: codenet_dff1bcfa3999a734_simple_seed
 * split: val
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
int solve(const int *arr, int n, int y) {
    int max_total = 0;
    for (int i = 0; i < n; ++i) {
        int changed = arr[i] * (100 + y) / 100;
        max_total = changed > max_total ? changed : max_total;
    }
    return max_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int n, int y)
{
    int factor = 100 + y;

    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vprod = __riscv_vmul_vx_i32m1(va, factor, vl);
        vint32m1_t vchanged = __riscv_vdiv_vx_i32m1(vprod, 100, vl);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vchanged, vl);
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vprod = __riscv_vmul_vx_i32m1(va, factor, vl);
        vint32m1_t vchanged = __riscv_vdiv_vx_i32m1(vprod, 100, vl);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vchanged, vl);
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
