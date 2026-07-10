/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5421
 * Dataset record id: teacher::codenet_d7dd58936bcf6ec1_simple_seed::grounded_direct_v1
 * sample_id: codenet_d7dd58936bcf6ec1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void dijkstra_relax_simple(int V, int s, const int *cost, int *d, int *used) {
    int u = 0;
    d[s] = 0;
    while (u < V) {
        used[u] = 0;
        if (u != s) {
            int cand = d[s] + cost[s * V + u];
            if (cand < d[u]) {
                d[u] = cand;
            }
        }
        u++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_relax_simple(int V, int s, const int *cost, int *d, int *used)
{
    d[s] = 0;

    if (V <= 0) {
        return;
    }

    int u = 0;
    const int32_t ds = (int32_t)d[s];
    const int row_base = s * V;

    const int32_t *cost_row = (const int32_t *)cost + row_base;
    int32_t *d32 = (int32_t *)d;
    int32_t *used32 = (int32_t *)used;

    if (s >= 0 && s < V) {
        while (u < s) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(s - u));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(used32 + u, vzero, vl);

            vint32m1_t vcost = __riscv_vle32_v_i32m1(cost_row + u, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1(d32 + u, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, ds, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vd, vcand, vl);
            __riscv_vse32_v_i32m1(d32 + u, vmin, vl);

            u += (int)vl;
        }

        used32[s] = 0;
        u = s + 1;
    }

    while (u < V) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - u));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(used32 + u, vzero, vl);

        vint32m1_t vcost = __riscv_vle32_v_i32m1(cost_row + u, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(d32 + u, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, ds, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d32 + u, vmin, vl);

        u += (int)vl;
    }
}
