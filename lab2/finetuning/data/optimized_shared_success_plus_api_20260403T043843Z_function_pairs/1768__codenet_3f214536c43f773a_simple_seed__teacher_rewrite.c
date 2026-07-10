/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1768
 * Dataset record id: teacher::codenet_3f214536c43f773a_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f214536c43f773a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed(const int *count0, int C, int R) {
    int ans = 0;
    for (int j = 0; j < C; ++j) {
        int v = count0[j];
        ans += (v > R - v) ? v : (R - v);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *count0, int C, int R)
{
    if (C <= 0) return 0;

    const int32_t *p = (const int32_t *)(const void *)count0;
    size_t n = (size_t)C;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1(n);

        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vint32m1_t rv = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1((int32_t)R, vl), v, vl);
        vint32m1_t m = __riscv_vmax_vv_i32m1(v, rv, vl);

        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, m, vl);

        p += vl;
        n -= vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t ans = 0;
    __riscv_vse32_v_i32m1(&ans, vsum, 1);
    return (int)ans;
}
