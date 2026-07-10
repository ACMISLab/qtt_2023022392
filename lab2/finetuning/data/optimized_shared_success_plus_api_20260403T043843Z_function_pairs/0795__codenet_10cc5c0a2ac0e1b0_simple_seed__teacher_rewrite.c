/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0795
 * Dataset record id: teacher::codenet_10cc5c0a2ac0e1b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_10cc5c0a2ac0e1b0_simple_seed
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
int init_distance_and_get_gy(const int *dot_second, int i, int H, int W, int *d, int inf) {
    int gy = dot_second[i + 1];
    int total = H * W;
    for (int k = 0; k < total; ++k) {
        d[k] = inf;
    }
    return gy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_get_gy(const int *dot_second, int i, int H, int W, int *d, int inf)
{
    int gy = dot_second[i + 1];
    int total = H * W;

    int k = 0;
    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + k), vinf, vl);
        k += (int)vl;
    }

    return gy;
}
