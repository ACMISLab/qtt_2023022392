/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0936
 * Dataset record id: teacher::codenet_1cac497e3f1b786b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1cac497e3f1b786b_simple_seed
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
int compute_tmax(const int *a, const int *b, int n, int x, int y) {
    int tmax = 0;
    for (int i = 0; i < n; ++i) {
        int m1 = a[i] * (100 + x) / 100;
        int m2 = b[i] * (100 + y) / 100;
        int sum = m1 + m2;
        tmax = sum > tmax ? sum : tmax;
    }
    return tmax;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_tmax(const int *a, const int *b, int n, int x, int y)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t sx = (int32_t)(100 + x);
    const int32_t sy = (int32_t)(100 + y);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        const vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vlmax);
        const vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vlmax);

        const vint32m1_t vma = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, sx, vlmax), 100, vlmax);
        const vint32m1_t vmb = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, sy, vlmax), 100, vlmax);
        const vint32m1_t vsum = __riscv_vadd_vv_i32m1(vma, vmb, vlmax);

        vmax = __riscv_vmax_vv_i32m1(vmax, vsum, vlmax);
    }

    const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    const vint32m1_t init = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, init, vlmax);
    int32_t tmax32 = 0;
    __riscv_vse32_v_i32m1(&tmax32, red, vl1);

    int tmax = (int)tmax32;
    for (; i < n; ++i) {
        int m1 = a[i] * (100 + x) / 100;
        int m2 = b[i] * (100 + y) / 100;
        int sum = m1 + m2;
        tmax = sum > tmax ? sum : tmax;
    }
    return tmax;
}
