/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3398
 * Dataset record id: teacher::codenet_813413ae83c83d9a_variant_a::grounded_direct_v1
 * sample_id: codenet_813413ae83c83d9a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int label_and_relax_csr(int n, const int *row_ptr, const int *col_idx, const int *edge_w,
                        int start, int label, int *vis, int *dist, int *work_q, int work_cap) {
    int head = 0;
    int tail = 0;
    int updates = 0;

    if (n <= 0 || start < 0 || start >= n || work_cap <= 0) {
        return 0;
    }

    vis[start] = label;
    work_q[tail++] = start;

    for (head = 0; head < tail; ++head) {
        int u = work_q[head];
        int du = dist[u];

        for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = col_idx[e];
            int cand = du + edge_w[e];

            if (cand < dist[v]) {
                dist[v] = cand;
                updates++;
            }

            if (vis[v] != label) {
                vis[v] = label;
                if (tail < work_cap) {
                    work_q[tail++] = v;
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int label_and_relax_csr(int n, const int *row_ptr, const int *col_idx, const int *edge_w, int start, int label, int *vis, int *dist, int *work_q, int work_cap)
{
    int tail = 0;
    int updates = 0;

    if (n <= 0 || start < 0 || start >= n || work_cap <= 0) {
        return 0;
    }

    vis[start] = label;
    work_q[tail++] = start;

    for (int head = 0; head < tail; ++head) {
        int u = work_q[head];
        int du = dist[u];
        int row_begin = row_ptr[u];
        int row_end = row_ptr[u + 1];

        for (int e = row_begin; e < row_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(row_end - e));
            vint32m1_t v_idx = __riscv_vle32_v_i32m1((const int32_t *)(col_idx + e), vl);
            vint32m1_t v_w = __riscv_vle32_v_i32m1((const int32_t *)(edge_w + e), vl);
            vint32m1_t v_cand = __riscv_vadd_vx_i32m1(v_w, du, vl);

            vuint32m1_t v_off = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(v_idx, 2, vl));

            vint32m1_t v_dist = __riscv_vluxei32_v_i32m1((const int32_t *)dist, v_off, vl);
            vbool32_t m_relax = __riscv_vmslt_vv_i32m1_b32(v_cand, v_dist, vl);
            __riscv_vsoxei32_v_i32m1_m(m_relax, (int32_t *)dist, v_off, v_cand, vl);
            updates += (int)__riscv_vcpop_m_b32(m_relax, vl);

            vint32m1_t v_vis = __riscv_vluxei32_v_i32m1((const int32_t *)vis, v_off, vl);
            vbool32_t m_new = __riscv_vmsne_vx_i32m1_b32(v_vis, label, vl);
            vint32m1_t v_label = __riscv_vmv_v_x_i32m1(label, vl);
            __riscv_vsoxei32_v_i32m1_m(m_new, (int32_t *)vis, v_off, v_label, vl);

            if (tail < work_cap) {
                size_t new_cnt = __riscv_vcpop_m_b32(m_new, vl);
                size_t space = (size_t)(work_cap - tail);
                size_t store_n = (new_cnt < space) ? new_cnt : space;
                if (store_n) {
                    vint32m1_t v_comp = __riscv_vcompress_vm_i32m1(v_idx, m_new, vl);
                    size_t vl_store = __riscv_vsetvl_e32m1(store_n);
                    __riscv_vse32_v_i32m1((int32_t *)(work_q + tail), v_comp, vl_store);
                    tail += (int)store_n;
                }
            }

            e += (int)vl;
        }
    }

    return updates;
}
