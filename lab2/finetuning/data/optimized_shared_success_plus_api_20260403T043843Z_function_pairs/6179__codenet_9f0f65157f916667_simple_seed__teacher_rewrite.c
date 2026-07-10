/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6179
 * Dataset record id: teacher::codenet_9f0f65157f916667_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9f0f65157f916667_simple_seed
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
int relax_node(int now, int cost, const int *edge_start, const int *edge_to, const int *edge_cost, int *min_cost) {
    if (min_cost[now] < cost) return 0;
    min_cost[now] = cost;
    int sum = 0;
    for (int i = edge_start[now]; i < edge_start[now + 1]; i++) {
        int next = edge_to[i];
        int nc = edge_cost[i];
        int new_cost = cost + nc;
        if (new_cost < min_cost[next]) {
            min_cost[next] = new_cost;
            sum++;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_node(int now, int cost, const int *edge_start, const int *edge_to, const int *edge_cost,
               int *min_cost) {
    if (min_cost[now] < cost) return 0;
    min_cost[now] = cost;

    int start = edge_start[now];
    int end = edge_start[now + 1];
    if (start >= end) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(end - start));
    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = start; i < end;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));

        vuint32m1_t vnext = __riscv_vle32_v_u32m1((const uint32_t *)(edge_to + i), vl);
        vint32m1_t vnc = __riscv_vle32_v_i32m1((const int32_t *)(edge_cost + i), vl);
        vint32m1_t vnew = __riscv_vadd_vx_i32m1(vnc, (int32_t)cost, vl);

        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vnext, 2, vl);
        vint32m1_t vold = __riscv_vluxei32_v_i32m1((const int32_t *)min_cost, voff, vl);

        vbool32_t vupd = __riscv_vmslt_vv_i32m1_b32(vnew, vold, vl);

        __riscv_vsuxei32_v_i32m1_m(vupd, (int32_t *)min_cost, voff, vnew, vl);
        vcnt = __riscv_vadd_vx_u32m1_m(vupd, vcnt, 1u, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlmax);
    uint32_t sum = __riscv_vmv_x_s_u32m1_u32(vsum);
    return (int)sum;
}
