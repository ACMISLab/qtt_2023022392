/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5126
 * Dataset record id: teacher::codenet_c9ab44c089f347b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_c9ab44c089f347b3_simple_seed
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
int select_min_cost_column(const int *D, int V, int INF) {
    int ans_c = 0;
    int ans_d = 0x7fffffff;
    for (int v = 0; v < V; ++v) {
        int cost = 0;
        for (int u = 0; u < V; ++u) {
            int d = D[u * V + v];
            cost += (d < INF) ? d : 0;
        }
        if (cost < ans_d) {
            ans_d = cost;
            ans_c = v;
        }
    }
    return ans_c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_min_cost_column(const int *D, int V, int INF)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
    int ans_c = 0;
    int ans_d = 0x7fffffff;

    if (V <= 0) {
        return 0;
    }

    int32_t costs[V];
    const int32_t *D32 = (const int32_t *)D;
    const int32_t inf = (int32_t)INF;

    for (int v = 0; v < V; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - v));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        const int32_t *row = D32 + v;
        for (int u = 0; u < V; ++u) {
            vint32m1_t vd = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t m = __riscv_vmslt_vx_i32m1_b32(vd, inf, vl);
            vint32m1_t vs = __riscv_vmerge_vxm_i32m1(vd, 0, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
            row += V;
        }

        __riscv_vse32_v_i32m1(costs + v, vacc, vl);
        v += (int)vl;
    }

    for (int v = 0; v < V; ++v) {
        int cost = (int)costs[v];
        if (cost < ans_d) {
            ans_d = cost;
            ans_c = v;
        }
    }

    return ans_c;
}
