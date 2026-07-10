/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4223
 * Dataset record id: teacher::codenet_a1ed965d19a6b2ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_a1ed965d19a6b2ea_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void init(int t[100][100]) {
    for (int k = 0; k < 100 * 100; ++k) {
        t[k / 100][k % 100] = 0;
    }
    t[0][1] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int t[100][100])
{
    int32_t *base = (int32_t *)&t[0][0];
    const size_t n = 100u * 100u;
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        __riscv_vse32_v_i32m1(base + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += vl;
    }
    t[0][1] = 1;
}
