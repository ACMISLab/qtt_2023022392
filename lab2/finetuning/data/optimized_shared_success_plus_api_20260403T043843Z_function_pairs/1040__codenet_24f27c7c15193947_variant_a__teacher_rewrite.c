/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1040
 * Dataset record id: teacher::codenet_24f27c7c15193947_variant_a::grounded_direct_v1
 * sample_id: codenet_24f27c7c15193947_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int update_tentative_costs_strided(const int *graph, int n, int u, int stride, const unsigned char *locked, int *cost, int *prev)
{
    if (graph == 0 || locked == 0 || cost == 0 || prev == 0) return -1;
    if (n <= 0 || u < 0 || u >= n) return -1;
    if (stride <= 0) stride = 1;
    if (locked[u]) return 0;

    int improved = 0;
    int row = u * n;
    int base_cost = cost[u];

    for (int lane = 0; lane < stride; ++lane) {
        for (int i = lane; i < n; i += stride) {
            int w = graph[row + i];
            if (i == u || locked[i] || w < 0 || base_cost < 0) {
                continue;
            }
            int candidate = base_cost + w;
            if (candidate < cost[i]) {
                cost[i] = candidate;
                prev[i] = u;
                improved++;
            }
        }
    }

    int frontier_sum = 0;
    for (int i = 0; i < n; ++i) {
        if (!locked[i] && cost[i] >= 0) {
            frontier_sum += cost[i];
        }
    }

    return improved + (frontier_sum & 255);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_tentative_costs_strided(const int *graph, int n, int u, int stride, const unsigned char *locked, int *cost, int *prev)
{
    if (graph == 0 || locked == 0 || cost == 0 || prev == 0) return -1;
    if (n <= 0 || u < 0 || u >= n) return -1;
    if (stride <= 0) stride = 1;
    if (locked[u]) return 0;

    int improved = 0;
    int row = u * n;
    int base_cost = cost[u];

    if (base_cost >= 0) {
        const int *rowp = graph + row;
        for (int lane = 0; lane < stride; ++lane) {
            for (int i = lane; i < n; i += stride) {
                int w = rowp[i];
                if (i == u || locked[i] || w < 0) {
                    continue;
                }
                int candidate = base_cost + w;
                if (candidate < cost[i]) {
                    cost[i] = candidate;
                    prev[i] = u;
                    improved++;
                }
            }
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vc = __riscv_vle32_v_i32m1(cost + i, vl);
        vc = __riscv_vmax_vx_i32m1(vc, 0, vl);

        vuint8mf4_t vlk = __riscv_vle8_v_u8mf4(locked + i, vl);
        vbool32_t munlocked = __riscv_vmseq_vx_u8mf4_b32(vlk, 0, vl);

        vsum = __riscv_vadd_vv_i32m1_m(munlocked, vsum, vc, vl);
        i += (int)vl;
    }
    vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int frontier_sum = __riscv_vmv_x_s_i32m1_i32(reduced);

    return improved + (frontier_sum & 255);
}
