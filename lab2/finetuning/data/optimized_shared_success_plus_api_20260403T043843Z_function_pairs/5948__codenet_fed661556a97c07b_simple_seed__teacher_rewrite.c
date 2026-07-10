/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5948
 * Dataset record id: teacher::codenet_fed661556a97c07b_simple_seed::grounded_direct_v1
 * sample_id: codenet_fed661556a97c07b_simple_seed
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
void init(int max_p, int max_c, int *dp) {
    for (int i = 0; i < max_p; ++i) {
        for (int j = 1; j <= max_c; ++j) {
            dp[i * (max_c + 1) + j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int max_p, int max_c, int *dp)
{
    if (max_p <= 0 || max_c <= 0) return;

    const int stride = max_c + 1;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < max_p; ++i) {
        int32_t *row = (int32_t *)(dp + i * stride + 1);
        int n = max_c;
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            __riscv_vse32_v_i32m1(row + j, vz, vl);
            j += (int)vl;
        }
    }
}
