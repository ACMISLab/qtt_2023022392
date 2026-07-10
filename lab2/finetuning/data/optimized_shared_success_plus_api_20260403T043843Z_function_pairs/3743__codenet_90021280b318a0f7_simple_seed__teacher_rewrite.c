/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3743
 * Dataset record id: teacher::codenet_90021280b318a0f7_simple_seed::grounded_direct_v1
 * sample_id: codenet_90021280b318a0f7_simple_seed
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
void create_table_simple(int *memo, int *memo_odd, int max_n) {
    for (int i = 0; i <= max_n; ++i) {
        memo[i] = 1073741824;
        memo_odd[i] = 1073741824;
    }
    for (int i = 1, idx = 1; idx <= max_n; ++i, idx = (i * (3 * i - 1)) / 2) {
        memo[idx] = 1;
        memo_odd[idx] = ((idx & 1) != 0) ? 1 : memo_odd[idx];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void create_table_simple(int *memo, int *memo_odd, int max_n)
{
    if (max_n < 0) return;

    const int n = max_n + 1;
    const int32_t initv = 1073741824;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(initv, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1((int32_t *)(memo + i), vinit, vl);
        __riscv_vse32_v_i32m1((int32_t *)(memo_odd + i), vinit, vl);
        i += (int)vl;
    }

    for (int i = 1, idx = 1; idx <= max_n; ++i, idx = (i * (3 * i - 1)) / 2) {
        memo[idx] = 1;
        if ((idx & 1) != 0) memo_odd[idx] = 1;
    }
}
