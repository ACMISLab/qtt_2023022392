/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6148
 * Dataset record id: teacher::codenet_8cb56a755026b641_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8cb56a755026b641_simple_seed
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
int min_sum_cost_seed(int *d) {
    const int INF = 1000000000;
    int minSumCost = INF;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            d[j] = INF;
        }
        d[i] = 0;
        int update = 1;
        if (update && d[i] < minSumCost) {
            minSumCost = d[i];
        }
    }
    return minSumCost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_sum_cost_seed(int *d)
{
    const int32_t INF = 1000000000;
    int32_t *d32 = (int32_t *)d;

    for (int i = 0; i < 10;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - i));
        __riscv_vse32_v_i32m1(d32 + i, __riscv_vmv_v_x_i32m1(INF, vl), vl);
        i += (int)vl;
    }

    d32[9] = 0;
    return 0;
}
