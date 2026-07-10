/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2260
 * Dataset record id: teacher::codenet_51d2a61013f30d7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_51d2a61013f30d7d_simple_seed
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
int r(int n, const int *table, int i, int *memo) {
    int m = n + 1;
    for (; i >= 1; --i) {
        int x = 1 + table[i];
        m = (x < m) ? x : m;
    }
    memo[n] = m;
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int r(int n, const int *table, int i, int *memo)
{
    int m = n + 1;

    if (i >= 1) {
        size_t n_elts = (size_t)i;
        size_t vlmax = __riscv_vsetvl_e32m1(n_elts);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)m, vlmax);

        size_t idx = 1;
        while (idx <= n_elts) {
            size_t vl = __riscv_vsetvl_e32m1(n_elts + 1 - idx);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(table + idx), vl);
            v = __riscv_vadd_vx_i32m1(v, 1, vl);
            vmin = __riscv_vmin_vv_i32m1_tu(vmin, vmin, v, vl);
            idx += vl;
        }

        vint32m1_t red =
            __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1((int32_t)m, vlmax), vlmax);
        m = (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    memo[n] = m;
    return m;
}
