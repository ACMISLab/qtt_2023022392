/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4687
 * Dataset record id: teacher::codenet_b5c45801c05c92db_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5c45801c05c92db_simple_seed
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
void relax_from_vertex(int V, int v, int *d, const int *cost, int *done) {
    done[v] = 1;
    for (int u = 0; u < V; u++) {
        int cand = d[v] + cost[v * V + u];
        if (cand < d[u]) {
            d[u] = cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_from_vertex(int V, int v, int *d, const int *cost, int *done)
{
    done[v] = 1;
    if (V <= 0) return;

    const int dv = d[v];
    const int *cost_row = cost + (v * V);

    for (int u = 0; u < V; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - u));
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost_row + u), vl);
        vint32m1_t vdu0 = __riscv_vle32_v_i32m1((const int32_t *)(d + u), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vdu0, vcand, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + u), vout, vl);
        u += (int)vl;
    }
}
