/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3920
 * Dataset record id: teacher::codenet_95e24611480c8f18_simple_seed::grounded_direct_v1
 * sample_id: codenet_95e24611480c8f18_simple_seed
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
void init_dist(int h, int w, int *dist, int inf, int src_r, int src_c) {
    for (int i = 0; i < h * w; ++i) {
        dist[i] = inf;
    }
    dist[src_r * w + src_c] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist(int h, int w, int *dist, int inf, int src_r, int src_c)
{
    int n = h * w;
    if (n > 0) {
        size_t i = 0;
        size_t n_u = (size_t)n;
        int32_t *base = (int32_t *)dist;
        while (i < n_u) {
            size_t vl = __riscv_vsetvl_e32m4(n_u - i);
            vint32m4_t v = __riscv_vmv_v_x_i32m4((int32_t)inf, vl);
            __riscv_vse32_v_i32m4(base + i, v, vl);
            i += vl;
        }
    }
    dist[src_r * w + src_c] = 0;
}
