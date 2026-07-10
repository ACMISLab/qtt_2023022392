/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2326
 * Dataset record id: teacher::codenet_5479561efcbcc621_simple_seed::grounded_direct_v1
 * sample_id: codenet_5479561efcbcc621_simple_seed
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
int sum_bfs_values(const int *values, int n) {
    int ans = 0;
    for (int i = 0; i < n; ++i)
        ans += values[i];
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_bfs_values(const int *values, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        v_acc = __riscv_vadd_vv_i32m1(v_acc, v, vl);
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_acc, v_zero, vl);
    int32_t ans = __riscv_vmv_x_s_i32m1_i32(v_red);

    for (; i < n; ++i) {
        ans += values[i];
    }

    return (int)ans;
}
