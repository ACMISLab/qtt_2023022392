/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6111
 * Dataset record id: teacher::codenet_72fedc4d84e2634c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_72fedc4d84e2634c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sum2(int n, int m, const int *restrict s) {
    int x = 0;
    for (int i = n; i < n + m; ++i) {
        x += s[i];
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum2(int n, int m, const int *restrict s)
{
    if (m <= 0) return 0;

    const int32_t *p = (const int32_t *)(s + n);
    size_t remaining = (size_t)m;

    size_t vlmax = __riscv_vsetvl_e32m1(remaining);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        p += vl;
        remaining -= vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}
