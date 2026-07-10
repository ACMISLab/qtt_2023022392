/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5345
 * Dataset record id: teacher::codenet_d46a419c474e9bf2_simple_seed::grounded_direct_v1
 * sample_id: codenet_d46a419c474e9bf2_simple_seed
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
void init_dist(int *dist, int H, int W, int limits) {
    for (int i = 0; i < H * W; ++i) {
        dist[i] = limits;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist(int *dist, int H, int W, int limits)
{
    int n = H * W;
    if (n <= 0) return;

    int32_t *p = (int32_t *)dist;
    size_t remaining = (size_t)n;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)limits, vl);
        __riscv_vse32_v_i32m8(p, v, vl);
        p += vl;
        remaining -= vl;
    }
}
