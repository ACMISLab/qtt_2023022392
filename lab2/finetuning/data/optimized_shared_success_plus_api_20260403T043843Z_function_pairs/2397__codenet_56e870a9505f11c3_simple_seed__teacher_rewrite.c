/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2397
 * Dataset record id: teacher::codenet_56e870a9505f11c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_56e870a9505f11c3_simple_seed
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
int assign_visit_order(int n, const int *cost, int *visited) {
    int order = 1;
    while (1) {
        int u = -1;
        for (int i = 0; i < n; i++) {
            if (visited[i] == 0 && (u == -1 || cost[i] < cost[u])) {
                u = i;
            }
        }
        if (u == -1) {
            break;
        }
        visited[u] = order;
        order++;
    }
    return order - 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int assign_visit_order(int n, const int *cost, int *visited)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t sentinel = (int32_t)0x7fffffff;
    int order = 1;
    while (1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vint32m1_t vbest_cost = __riscv_vmv_v_x_i32m1(sentinel, vlmax);
        vint32m1_t vbest_idx = __riscv_vmv_v_x_i32m1(sentinel, vlmax);
        vint32m1_t vsentinel = vbest_cost;
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

        for (int base = 0; base < n; base += (int)vlmax) {
            size_t remain = (size_t)(n - base);
            vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, remain, vlmax);

            vint32m1_t vvisited =
                __riscv_vle32_v_i32m1_m(in_range, (const int32_t *)(visited + base), vlmax);
            vvisited = __riscv_vmerge_vvm_i32m1(vone, vvisited, in_range, vlmax);

            vint32m1_t vcost = __riscv_vle32_v_i32m1_m(in_range, (const int32_t *)(cost + base), vlmax);
            vcost = __riscv_vmerge_vvm_i32m1(vsentinel, vcost, in_range, vlmax);

            vbool32_t unvisited = __riscv_vmseq_vx_i32m1_b32(vvisited, 0, vlmax);
            vint32m1_t cand_cost = __riscv_vmerge_vvm_i32m1(vsentinel, vcost, unvisited, vlmax);

            vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vlmax);
            vint32m1_t cand_idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);

            vbool32_t cost_lt = __riscv_vmslt_vv_i32m1_b32(cand_cost, vbest_cost, vlmax);
            vbool32_t cost_eq = __riscv_vmseq_vv_i32m1_b32(cand_cost, vbest_cost, vlmax);
            vbool32_t idx_lt = __riscv_vmslt_vv_i32m1_b32(cand_idx, vbest_idx, vlmax);
            vbool32_t eq_and_idx = __riscv_vmand_mm_b32(cost_eq, idx_lt, vlmax);
            vbool32_t better = __riscv_vmor_mm_b32(cost_lt, eq_and_idx, vlmax);
            better = __riscv_vmand_mm_b32(unvisited, better, vlmax);

            vbest_cost = __riscv_vmerge_vvm_i32m1(vbest_cost, cand_cost, better, vlmax);
            vbest_idx = __riscv_vmerge_vvm_i32m1(vbest_idx, cand_idx, better, vlmax);
        }

        vint32m1_t vmin_cost = __riscv_vredmin_vs_i32m1_i32m1(vbest_cost, vsentinel, vlmax);
        int32_t min_cost = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&min_cost, vmin_cost, vl1);

        vbool32_t is_min = __riscv_vmseq_vx_i32m1_b32(vbest_cost, min_cost, vlmax);
        vint32m1_t idx_sel = __riscv_vmerge_vvm_i32m1(vsentinel, vbest_idx, is_min, vlmax);

        vint32m1_t vmin_idx = __riscv_vredmin_vs_i32m1_i32m1(idx_sel, vsentinel, vlmax);
        int32_t u = sentinel;
        __riscv_vse32_v_i32m1(&u, vmin_idx, vl1);

        if (u == sentinel) {
            break;
        }
        visited[(int)u] = order;
        order++;
    }
    return order - 1;
}
