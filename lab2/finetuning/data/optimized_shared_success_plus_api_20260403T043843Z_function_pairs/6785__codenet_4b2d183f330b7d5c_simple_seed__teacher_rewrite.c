/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6785
 * Dataset record id: teacher::codenet_4b2d183f330b7d5c_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b2d183f330b7d5c_simple_seed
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
void dic(int ans[]) {
    for (int s = 0; s < 10; ++s) {
        int sum = 0;
        int base = ans[s];
        for (int i = 0; i < 10; ++i) {
            int d = ans[i] - base;
            if (d < 0) {
                d = -d;
            }
            sum += d;
        }
        ans[s] = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dic(int ans[])
{
    for (int s = 0; s < 10; ++s) {
        int32_t base = (int32_t)ans[s];
        size_t vl = __riscv_vsetvl_e32m1(10);
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)ans, vl);
        vint32m1_t vd = __riscv_vsub_vx_i32m1(va, base, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vd, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vd, vneg, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vabs, vzero, vl);
        int32_t sum;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        ans[s] = (int)sum;
    }
}
