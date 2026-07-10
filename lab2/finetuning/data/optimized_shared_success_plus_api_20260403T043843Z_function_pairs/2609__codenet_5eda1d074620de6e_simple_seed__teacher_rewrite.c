/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2609
 * Dataset record id: teacher::codenet_5eda1d074620de6e_simple_seed::grounded_direct_v1
 * sample_id: codenet_5eda1d074620de6e_simple_seed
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
void relax_unvisited(int sum, int u, int min_dist, const int *g, int *dis, int *vis) {
    if (u == -1) return;
    vis[u] = 1;
    for (int j = 0; j <= sum; ++j) {
        if (vis[j]) continue;
        int candidate = g[u * (sum + 1) + j] + min_dist;
        if (dis[j] > candidate) dis[j] = candidate;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_unvisited(int sum, int u, int min_dist, const int *g, int *dis, int *vis)
{
    if (u == -1) return;

    vis[u] = 1;

    if (sum < 0) return;
    const int n = sum + 1;

    const int *row = g + (size_t)u * (size_t)n;

    int j = 0;
    while (j < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

        const vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
        const vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

        const vint32m1_t vg = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
        const vint32m1_t vcand = __riscv_vadd_vx_i32m1(vg, (int32_t)min_dist, vl);

        const vint32m1_t vdis = __riscv_vle32_v_i32m1((const int32_t *)(dis + j), vl);
        const vint32m1_t vmin = __riscv_vmin_vv_i32m1(vdis, vcand, vl);
        __riscv_vse32_v_i32m1_m(munvis, (int32_t *)(dis + j), vmin, vl);

        j += (int)vl;
    }
}
