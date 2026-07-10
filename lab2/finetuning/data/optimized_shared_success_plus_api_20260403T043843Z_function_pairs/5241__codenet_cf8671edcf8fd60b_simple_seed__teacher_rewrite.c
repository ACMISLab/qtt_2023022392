/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5241
 * Dataset record id: teacher::codenet_cf8671edcf8fd60b_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf8671edcf8fd60b_simple_seed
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
void solve(int n, int p, int *restrict d) {
    for (int i = 0; i < n; ++i) {
        d[i] = 0;
    }
    int w = p;
    while (w > 0) {
        --w;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int n, int p, int *restrict d)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), vz, vl);
        i += (int)vl;
    }

    int w = p;
    while (w > 0) {
        --w;
    }
}
