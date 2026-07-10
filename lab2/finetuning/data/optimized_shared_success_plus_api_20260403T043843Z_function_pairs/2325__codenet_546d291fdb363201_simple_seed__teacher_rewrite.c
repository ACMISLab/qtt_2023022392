/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2325
 * Dataset record id: teacher::codenet_546d291fdb363201_simple_seed::grounded_direct_v1
 * sample_id: codenet_546d291fdb363201_simple_seed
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
void simple_seed(int ans[21], int memo[21], int x) {
    for (int j = x; j < 21; ++j) {
        memo[j - x] += ans[j];
    }
    for (int j = 0; j < 21; ++j) {
        ans[j] = memo[j];
        memo[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int ans[21], int memo[21], int x)
{
    int32_t *ans32 = (int32_t *)ans;
    int32_t *memo32 = (int32_t *)memo;

    if (x < 21) {
        int n1 = 21 - x;
        int i = 0;
        while (i < n1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
            vint32m1_t vm = __riscv_vle32_v_i32m1(memo32 + i, vl);
            vint32m1_t va = __riscv_vle32_v_i32m1(ans32 + x + i, vl);
            vint32m1_t vs = __riscv_vadd_vv_i32m1(vm, va, vl);
            __riscv_vse32_v_i32m1(memo32 + i, vs, vl);
            i += (int)vl;
        }
    }

    {
        int i = 0;
        while (i < 21) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(21 - i));
            vint32m1_t vm = __riscv_vle32_v_i32m1(memo32 + i, vl);
            __riscv_vse32_v_i32m1(ans32 + i, vm, vl);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(memo32 + i, vz, vl);
            i += (int)vl;
        }
    }
}
