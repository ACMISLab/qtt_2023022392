/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3145
 * Dataset record id: teacher::codenet_775c265ebca3e307_variant_a::grounded_direct_v1
 * sample_id: codenet_775c265ebca3e307_variant_a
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
int collect_zero_cost_reach(
    int start,
    int node_count,
    const int *row_offsets,
    const int *col_indices,
    const int *edge_cost,
    int *stack,
    unsigned char *visited,
    int *order,
    long long *score_out
) {
    long long score = 0;
    if (score_out != 0) {
        *score_out = 0;
    }
    if (row_offsets == 0 || col_indices == 0 || edge_cost == 0 ||
        stack == 0 || visited == 0 || order == 0 ||
        node_count <= 0 || start < 0 || start >= node_count) {
        return 0;
    }

    for (int i = 0; i < node_count; ++i) {
        visited[i] = 0;
    }

    int top = 0;
    int count = 0;
    stack[top++] = start;
    visited[start] = 1;

    while (top > 0) {
        int u = stack[--top];
        order[count++] = u;

        int begin = row_offsets[u];
        int end = row_offsets[u + 1];
        for (int e = begin; e < end; ++e) {
            int v = *(col_indices + e);
            int w = *(edge_cost + e);

            if (w == 0) {
                score += (long long)(u + 1) * (long long)(v + 1);
                if (v >= 0 && v < node_count && visited[v] == 0) {
                    visited[v] = 1;
                    if (top < node_count) {
                        stack[top++] = v;
                    }
                }
            } else if ((w & 1) == 0) {
                score -= (long long)w;
            }
        }
    }

    if (score_out != 0) {
        *score_out = score;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_zero_cost_reach(int start, int node_count, const int *row_offsets, const int *col_indices, const int *edge_cost, int *stack, unsigned char *visited, int *order, long long *score_out)
{
    long long score = 0;
    if (score_out != 0) {
        *score_out = 0;
    }
    if (row_offsets == 0 || col_indices == 0 || edge_cost == 0 ||
        stack == 0 || visited == 0 || order == 0 ||
        node_count <= 0 || start < 0 || start >= node_count) {
        return 0;
    }

    for (int i = 0; i < node_count; ++i) {
        visited[i] = 0;
    }

    int top = 0;
    int count = 0;
    stack[top++] = start;
    visited[start] = 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vscore = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (top > 0) {
        int u = stack[--top];
        order[count++] = u;

        int begin = row_offsets[u];
        int end = row_offsets[u + 1];
        int e = begin;
        while (e < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - e));
            vint32m1_t v_vec = __riscv_vle32_v_i32m1((const int32_t *)(col_indices + e), vl);
            vint32m1_t w_vec = __riscv_vle32_v_i32m1((const int32_t *)(edge_cost + e), vl);

            vbool32_t m_w0 = __riscv_vmseq_vx_i32m1_b32(w_vec, 0, vl);
            vint32m1_t w_and1 = __riscv_vand_vx_i32m1(w_vec, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(w_and1, 0, vl);
            vbool32_t m_not_w0 = __riscv_vmnot_m_b32(m_w0, vl);
            vbool32_t m_even_nz = __riscv_vmand_mm_b32(m_even, m_not_w0, vl);

            vint32m1_t vp1 = __riscv_vadd_vx_i32m1(v_vec, 1, vl);
            vint64m2_t c0 = __riscv_vwmul_vx_i64m2(vp1, u + 1, vl);
            c0 = __riscv_vmerge_vxm_i64m2(c0, 0, m_not_w0, vl);
            vscore = __riscv_vadd_vv_i64m2(vscore, c0, vl);

            vint64m2_t w64 = __riscv_vwadd_vx_i64m2(w_vec, 0, vl);
            w64 = __riscv_vneg_v_i64m2(w64, vl);
            vbool32_t m_not_even_nz = __riscv_vmnot_m_b32(m_even_nz, vl);
            w64 = __riscv_vmerge_vxm_i64m2(w64, 0, m_not_even_nz, vl);
            vscore = __riscv_vadd_vv_i64m2(vscore, w64, vl);

            e += (int)vl;
        }

        for (int ee = begin; ee < end; ++ee) {
            int v = col_indices[ee];
            int w = edge_cost[ee];
            if (w == 0) {
                if (v >= 0 && v < node_count && visited[v] == 0) {
                    visited[v] = 1;
                    if (top < node_count) {
                        stack[top++] = v;
                    }
                }
            }
        }
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vscore, vzero1, vlmax);
    int64_t score64 = 0;
    __riscv_vse64_v_i64m1(&score64, red, 1);
    score = (long long)score64;

    if (score_out != 0) {
        *score_out = score;
    }
    return count;
}
