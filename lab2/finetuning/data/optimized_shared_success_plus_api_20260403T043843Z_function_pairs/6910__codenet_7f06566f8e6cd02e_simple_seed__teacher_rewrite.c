/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6910
 * Dataset record id: teacher::codenet_7f06566f8e6cd02e_simple_seed::grounded_direct_v1
 * sample_id: codenet_7f06566f8e6cd02e_simple_seed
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
void knapsack_step_simple(const int *dp_prev, int *dp_next, int add_val, int max_j) {
    for (int j = 0; j <= max_j; ++j) {
        int base = dp_prev[j];
        int take = (j >= add_val) ? (dp_prev[j - add_val] + 1) : base;
        dp_next[j] = (take < base) ? take : base;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void knapsack_step_simple(const int *dp_prev, int *dp_next, int add_val, int max_j)
{
    if (max_j < 0) return;

    int n = max_j + 1;
    int j = 0;

    int prefix_end = 0;
    if (add_val > 0) {
        prefix_end = add_val;
        if (prefix_end > n) prefix_end = n;
    }

    for (; j < prefix_end; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(prefix_end - j));
        vint32m4_t vbase = __riscv_vle32_v_i32m4(dp_prev + j, vl);
        __riscv_vse32_v_i32m4(dp_next + j, vbase, vl);
        j += (int)vl;
    }

    for (; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));
        vint32m4_t vbase = __riscv_vle32_v_i32m4(dp_prev + j, vl);
        vint32m4_t vprev = __riscv_vle32_v_i32m4(dp_prev + (j - add_val), vl);
        vint32m4_t vtake = __riscv_vadd_vx_i32m4(vprev, 1, vl);
        vint32m4_t vout = __riscv_vmin_vv_i32m4(vtake, vbase, vl);
        __riscv_vse32_v_i32m4(dp_next + j, vout, vl);
        j += (int)vl;
    }
}
