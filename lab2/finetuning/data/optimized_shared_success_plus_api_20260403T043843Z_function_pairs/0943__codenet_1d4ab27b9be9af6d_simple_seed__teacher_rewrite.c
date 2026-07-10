/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0943
 * Dataset record id: teacher::codenet_1d4ab27b9be9af6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d4ab27b9be9af6d_simple_seed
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
void init_grid_dist(int mx, int my, int *d, int inf) {
    for (int i = 0; i < mx; i++) {
        for (int j = 0; j < my; j++) {
            d[i * my + j] = inf;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_grid_dist(int mx, int my, int *d, int inf)
{
    if (mx <= 0 || my <= 0) return;

    size_t remaining = (size_t)mx * (size_t)my;
    int32_t *p = (int32_t *)d;
    const int32_t inf32 = (int32_t)inf;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf32, vl);
        __riscv_vse32_v_i32m1(p, vinf, vl);
        p += vl;
        remaining -= vl;
    }
}
