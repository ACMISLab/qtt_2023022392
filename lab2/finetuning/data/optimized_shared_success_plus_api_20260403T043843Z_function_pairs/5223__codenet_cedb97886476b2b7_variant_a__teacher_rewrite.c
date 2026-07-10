/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5223
 * Dataset record id: teacher::codenet_cedb97886476b2b7_variant_a::grounded_direct_v1
 * sample_id: codenet_cedb97886476b2b7_variant_a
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
int relax_frontier_csr(int vertex_count, const int *row_ptr, const int *col_idx, const int *edge_w, int source, int inf_value, int *dist, int *frontier, int *next_frontier)
{
    int i;
    for (i = 0; i < vertex_count; ++i) {
        dist[i] = inf_value;
        frontier[i] = 0;
        next_frontier[i] = 0;
    }
    dist[source] = 0;
    frontier[source] = 1;

    int pass = 0;
    int any_update = 1;
    while (any_update && pass < vertex_count - 1) {
        any_update = 0;
        for (i = 0; i < vertex_count; ++i) {
            next_frontier[i] = 0;
        }

        for (i = 0; i < vertex_count; ++i) {
            if (frontier[i] == 0 || dist[i] == inf_value) {
                continue;
            }

            int e;
            int di = dist[i];
            for (e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
                int v = col_idx[e];
                int candidate = di + edge_w[e];
                if (candidate < dist[v]) {
                    dist[v] = candidate;
                    next_frontier[v] = 1;
                    any_update = 1;
                }
            }
        }

        for (i = 0; i < vertex_count; ++i) {
            frontier[i] = next_frontier[i];
        }
        ++pass;
    }

    int reachable_count = 0;
    for (i = 0; i < vertex_count; ++i) {
        if (dist[i] != inf_value) {
            reachable_count += 1;
        }
    }

    return reachable_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_frontier_csr(int vertex_count, const int *row_ptr, const int *col_idx, const int *edge_w, int source, int inf_value, int *dist, int *frontier, int *next_frontier)
{
    int i;
    for (i = 0; i < vertex_count;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(vertex_count - i));
        vint32m8_t v_inf = __riscv_vmv_v_x_i32m8(inf_value, vl);
        vint32m8_t v_zero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)dist + i, v_inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)frontier + i, v_zero, vl);
        __riscv_vse32_v_i32m8((int32_t *)next_frontier + i, v_zero, vl);
        i += (int)vl;
    }

    dist[source] = 0;
    frontier[source] = 1;

    int pass = 0;
    int any_update = 1;
    while (any_update && pass < vertex_count - 1) {
        any_update = 0;

        for (i = 0; i < vertex_count;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(vertex_count - i));
            vint32m8_t v_zero = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)next_frontier + i, v_zero, vl);
            i += (int)vl;
        }

        for (i = 0; i < vertex_count; ++i) {
            if (frontier[i] == 0 || dist[i] == inf_value) {
                continue;
            }

            int di = dist[i];
            int e = row_ptr[i];
            int e_end = row_ptr[i + 1];
            while (e < e_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(e_end - e));
                vuint32m1_t v_idx = __riscv_vle32_v_u32m1((const uint32_t *)(col_idx + e), vl);
                vint32m1_t v_w = __riscv_vle32_v_i32m1((const int32_t *)(edge_w + e), vl);
                vint32m1_t v_candidate = __riscv_vadd_vx_i32m1(v_w, di, vl);

                vuint32m1_t v_off = __riscv_vsll_vx_u32m1(v_idx, 2, vl);
                vint32m1_t v_old = __riscv_vluxei32_v_i32m1((const int32_t *)dist, v_off, vl);
                vbool32_t m_upd = __riscv_vmslt_vv_i32m1_b32(v_candidate, v_old, vl);

                if (!any_update && __riscv_vcpop_m_b32(m_upd, vl) != 0) {
                    any_update = 1;
                }

                __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)dist, v_off, v_candidate, vl);
                vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)next_frontier, v_off, v_one, vl);

                e += (int)vl;
            }
        }

        for (i = 0; i < vertex_count;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(vertex_count - i));
            vint32m8_t v_next = __riscv_vle32_v_i32m8((const int32_t *)next_frontier + i, vl);
            __riscv_vse32_v_i32m8((int32_t *)frontier + i, v_next, vl);
            i += (int)vl;
        }

        ++pass;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)vertex_count);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (i = 0; i < vertex_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(vertex_count - i));
        vint32m1_t v_dist = __riscv_vle32_v_i32m1((const int32_t *)dist + i, vl);
        vbool32_t m_reach = __riscv_vmsne_vx_i32m1_b32(v_dist, inf_value, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(m_reach, vcnt, 1, vl);
        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, v_zero, vlr);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
