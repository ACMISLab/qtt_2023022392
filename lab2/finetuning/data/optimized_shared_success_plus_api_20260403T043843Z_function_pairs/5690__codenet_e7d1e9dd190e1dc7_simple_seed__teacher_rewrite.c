/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5690
 * Dataset record id: teacher::codenet_e7d1e9dd190e1dc7_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7d1e9dd190e1dc7_simple_seed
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
void init_dist(int *dist, int h, int w, int goal_x, int goal_y, int inf) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        dist[i] = inf;
    }
    dist[goal_y * w + goal_x] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist(int *dist, int h, int w, int goal_x, int goal_y, int inf)
{
    int total = h * w;
    if (total > 0) {
        size_t n = (size_t)total;
        size_t i = 0;
        int32_t *p = (int32_t *)dist;
        int32_t inf32 = (int32_t)inf;

        while (n > 0) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(inf32, vl);
            __riscv_vse32_v_i32m1(p + i, v, vl);
            i += vl;
            n -= vl;
        }
    }

    dist[goal_y * w + goal_x] = 0;
}
