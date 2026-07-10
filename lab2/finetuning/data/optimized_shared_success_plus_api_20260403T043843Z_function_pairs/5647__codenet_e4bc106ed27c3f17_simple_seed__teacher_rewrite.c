/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5647
 * Dataset record id: teacher::codenet_e4bc106ed27c3f17_simple_seed::grounded_direct_v1
 * sample_id: codenet_e4bc106ed27c3f17_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_fp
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
void BELLMANFORD_fp(int point, int n, int m, const int *edges, const float *w, float *cost){
    float neg_inf = -3.402823466e38f;
    if ((unsigned)point > (unsigned)n) point = 0;
    for(int i = 0; i <= n; ++i) cost[i] = neg_inf;
    cost[point] = 0.0f;
    for(int it = 0; it < n - 1; ++it){
        for(int e = 0; e < m; ++e){
            int u = edges[2 * e];
            int v = edges[2 * e + 1];
            float cu = cost[u];
            float cand = cu + w[e];
            if (cost[v] < cand) cost[v] = cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void BELLMANFORD_fp(int point, int n, int m, const int *edges, const float *w, float *cost)
{
    float neg_inf = -3.402823466e38f;
    if ((unsigned)point > (unsigned)n) point = 0;

    int len = n + 1;
    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));
        vfloat32m8_t vni = __riscv_vfmv_v_f_f32m8(neg_inf, vl);
        __riscv_vse32_v_f32m8(cost + i, vni, vl);
        i += (int)vl;
    }

    cost[point] = 0.0f;

    for (int it = 0; it < n - 1; ++it) {
        for (int e = 0; e < m; ++e) {
            int u = edges[2 * e];
            int v = edges[2 * e + 1];
            float cu = cost[u];
            float cand = cu + w[e];
            if (cost[v] < cand) cost[v] = cand;
        }
    }
}
