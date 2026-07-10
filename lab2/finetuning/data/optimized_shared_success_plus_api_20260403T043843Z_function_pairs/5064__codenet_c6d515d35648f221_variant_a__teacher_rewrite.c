/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5064
 * Dataset record id: teacher::codenet_c6d515d35648f221_variant_a::grounded_direct_v1
 * sample_id: codenet_c6d515d35648f221_variant_a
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
int mark_reachable_levels(int nV, const int *row_ptr, const int *col_idx, int src, int max_rounds, int *visited) {
    int v;
    int round;
    int reached = 0;

    if (nV <= 0 || row_ptr == 0 || col_idx == 0 || visited == 0) return 0;

    for (v = 0; v < nV; ++v) visited[v] = -1;
    if (src < 0 || src >= nV) return 0;
    visited[src] = 0;

    if (max_rounds <= 0 || max_rounds > nV - 1) max_rounds = nV - 1;

    for (round = 0; round < max_rounds; ++round) {
        int changed = 0;
        for (v = 0; v < nV; ++v) {
            int level = visited[v];
            int begin;
            int end;
            int e;

            if (level < 0) continue;

            begin = row_ptr[v];
            end = row_ptr[v + 1];
            for (e = begin; e < end; ++e) {
                int to = col_idx[e];
                if ((unsigned)to >= (unsigned)nV) continue;
                if (visited[to] < 0 || visited[to] > level + 1) {
                    visited[to] = level + 1;
                    ++changed;
                }
            }
        }
        if (changed == 0) break;
    }

    for (v = 0; v < nV; ++v) {
        if (visited[v] >= 0) ++reached;
    }

    return reached;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_reachable_levels(int nV, const int *row_ptr, const int *col_idx, int src, int max_rounds, int *visited)
{
    int v;
    int round;
    int reached = 0;

    if (nV <= 0 || row_ptr == 0 || col_idx == 0 || visited == 0) return 0;

    for (v = 0; v < nV; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nV - v));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(visited + v, vneg1, vl);
        v += (int)vl;
    }

    if (src < 0 || src >= nV) return 0;
    visited[src] = 0;

    if (max_rounds <= 0 || max_rounds > nV - 1) max_rounds = nV - 1;

    for (round = 0; round < max_rounds; ++round) {
        int changed_any = 0;

        for (v = 0; v < nV; ++v) {
            int level = visited[v];
            int begin;
            int end;
            int e;

            if (level < 0) continue;

            begin = row_ptr[v];
            end = row_ptr[v + 1];
            e = begin;
            const int lvl1 = level + 1;

            while (e < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - e));

                vint32m1_t vto_i = __riscv_vle32_v_i32m1(col_idx + e, vl);
                vuint32m1_t vto_u = __riscv_vreinterpret_v_i32m1_u32m1(vto_i);
                vbool32_t m_valid =
                    __riscv_vmsltu_vx_u32m1_b32(vto_u, (unsigned)nV, vl);

                vuint32m1_t voff = __riscv_vsll_vx_u32m1(vto_u, 2, vl);
                vint32m1_t vvis =
                    __riscv_vluxei32_v_i32m1_m(m_valid, (const int32_t *)visited, voff, vl);

                vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vvis, 0, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vvis, lvl1, vl);
                vbool32_t m_need = __riscv_vmor_mm_b32(m_lt0, m_gt, vl);
                vbool32_t m_upd = __riscv_vmand_mm_b32(m_valid, m_need, vl);

                if (!changed_any && __riscv_vfirst_m_b32(m_upd, vl) >= 0) {
                    changed_any = 1;
                }

                vint32m1_t vnew = __riscv_vmv_v_x_i32m1(lvl1, vl);
                __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)visited, voff, vnew, vl);

                e += (int)vl;
            }
        }

        if (!changed_any) break;
    }

    for (v = 0; v < nV; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nV - v));
        vint32m1_t vvis = __riscv_vle32_v_i32m1(visited + v, vl);
        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vvis, 0, vl);
        reached += (int)__riscv_vcpop_m_b32(m_ge0, vl);
        v += (int)vl;
    }

    return reached;
}
