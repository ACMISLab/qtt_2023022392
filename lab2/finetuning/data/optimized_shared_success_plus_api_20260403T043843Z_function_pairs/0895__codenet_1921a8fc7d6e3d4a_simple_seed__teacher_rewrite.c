/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0895
 * Dataset record id: teacher::codenet_1921a8fc7d6e3d4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_1921a8fc7d6e3d4a_simple_seed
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
void update_dp_row_simple(const int *prev, int *curr, int n, int add_val) {
    for (int j = 0; j < n; ++j) {
        int base = prev[j];
        int take = (j >= add_val) ? (prev[j - add_val] + 1) : base;
        curr[j] = (take < base) ? take : base;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp_row_simple(const int *prev, int *curr, int n, int add_val)
{
    if (n <= 0) {
        return;
    }

    if (add_val <= 0) {
        for (int j = 0; j < n; ++j) {
            int base = prev[j];
            int take = (j >= add_val) ? (prev[j - add_val] + 1) : base;
            curr[j] = (take < base) ? take : base;
        }
        return;
    }

    if (add_val >= n) {
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)prev + j, vl);
            __riscv_vse32_v_i32m1((int32_t *)curr + j, vbase, vl);
            j += (int)vl;
        }
        return;
    }

    for (int j = 0; j < add_val; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(add_val - j));
        vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)prev + j, vl);
        __riscv_vse32_v_i32m1((int32_t *)curr + j, vbase, vl);
        j += (int)vl;
    }

    for (int j = add_val; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)prev + j, vl);
        vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)prev + (j - add_val), vl);
        vint32m1_t vtake = __riscv_vadd_vx_i32m1(vsrc, 1, vl);
        vint32m1_t vres = __riscv_vmin_vv_i32m1(vtake, vbase, vl);
        __riscv_vse32_v_i32m1((int32_t *)curr + j, vres, vl);
        j += (int)vl;
    }
}
