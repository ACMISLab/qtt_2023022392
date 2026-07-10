/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4001
 * Dataset record id: teacher::codenet_9a16dda8f7057c2e_simple_seed::grounded_direct_v1
 * sample_id: codenet_9a16dda8f7057c2e_simple_seed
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
void solve(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        int v = a[i];
        a[i] = v * v + v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int *a, int n)
{
    int i = 0;
    int32_t *ap = (int32_t *)a;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(ap + i, vl);
        vint32m1_t vout =
            __riscv_vadd_vv_i32m1(__riscv_vmul_vv_i32m1(va, va, vl), va, vl);
        __riscv_vse32_v_i32m1(ap + i, vout, vl);
        i += (int)vl;
    }
}
