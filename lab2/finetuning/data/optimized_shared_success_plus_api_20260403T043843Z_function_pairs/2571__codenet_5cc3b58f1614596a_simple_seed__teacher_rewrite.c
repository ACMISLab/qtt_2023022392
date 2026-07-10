/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2571
 * Dataset record id: teacher::codenet_5cc3b58f1614596a_simple_seed::grounded_direct_v1
 * sample_id: codenet_5cc3b58f1614596a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void init_grid_dist(int h, int w, int sy, int sx, int *d) {
    int n = h * w;
    for (int i = 0; i < n; i++) {
        d[i] = 1000000000;
    }
    d[sy * w + sx] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_grid_dist(int h, int w, int sy, int sx, int *d)
{
    int n = h * w;
    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vint32m1_t vfill = __riscv_vmv_v_x_i32m1(1000000000, vlmax);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            __riscv_vse32_v_i32m1((int32_t *)(d + i), vfill, vl);
            i += (int)vl;
        }
    }
    d[sy * w + sx] = 0;
}
