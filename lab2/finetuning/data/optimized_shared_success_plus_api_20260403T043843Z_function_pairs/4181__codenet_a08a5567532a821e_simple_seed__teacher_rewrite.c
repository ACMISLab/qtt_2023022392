/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4181
 * Dataset record id: teacher::codenet_a08a5567532a821e_simple_seed::grounded_direct_v1
 * sample_id: codenet_a08a5567532a821e_simple_seed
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
void init_dist_vis(int m, int s, const int *maps, int *dist, int *vis) {
    for (int i = 0; i <= m; ++i) {
        dist[i] = maps[s * (m + 1) + i];
    }
    for (int i = 0; i <= m; ++i) {
        vis[i] = 0;
    }
    vis[s] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist_vis(int m, int s, const int *maps, int *dist, int *vis)
{
    if (m >= 0) {
        size_t n = (size_t)(m + 1);

        int base = s * (m + 1);
        const int32_t *src = (const int32_t *)(maps + base);
        int32_t *dst = (int32_t *)dist;

        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += vl;
        }

        int32_t *vptr = (int32_t *)vis;
        for (size_t i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(vptr + i, vz, vl);
            i += vl;
        }
    }

    vis[s] = 1;
}
