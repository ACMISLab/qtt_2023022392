/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0622
 * Dataset record id: teacher::codenet_0174f7ba44589464_simple_seed::grounded_direct_v1
 * sample_id: codenet_0174f7ba44589464_simple_seed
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
void init_bfs_dist(int *dist, int h, int w, int inf) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        dist[i] = inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_bfs_dist(int *dist, int h, int w, int inf)
{
    int total = h * w;
    if (total <= 0) {
        return;
    }

    int32_t *p = (int32_t *)dist;
    size_t remaining = (size_t)total;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t vinf = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8(p, vinf, vl);
        p += vl;
        remaining -= vl;
    }
}
