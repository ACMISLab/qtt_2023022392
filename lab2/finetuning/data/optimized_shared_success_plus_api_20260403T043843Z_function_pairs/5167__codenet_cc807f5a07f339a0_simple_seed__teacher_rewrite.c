/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5167
 * Dataset record id: teacher::codenet_cc807f5a07f339a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_cc807f5a07f339a0_simple_seed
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
int solve_simple(int R, int *bit) {
    int ans = 0;
    for (int i = 0; i < (1 << R); ++i) {
        int cur = 0;
        for (int j = 0; j < R; ++j) {
            bit[j] = (i >> j) & 1;
            cur += bit[j];
        }
        if (cur > ans) {
            ans = cur;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_simple(int R, int *bit)
{
    if (R <= 0) {
        return 0;
    }

    int32_t *p = (int32_t *)bit;
    int n = R;
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        __riscv_vse32_v_i32m1(p, __riscv_vmv_v_x_i32m1(1, vl), vl);
        p += vl;
        n -= (int)vl;
    }

    return R;
}
