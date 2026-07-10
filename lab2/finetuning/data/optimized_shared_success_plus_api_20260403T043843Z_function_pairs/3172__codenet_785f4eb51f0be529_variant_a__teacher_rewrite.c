/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3172
 * Dataset record id: teacher::codenet_785f4eb51f0be529_variant_a::grounded_direct_v1
 * sample_id: codenet_785f4eb51f0be529_variant_a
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
int relax_padded_dense_graph(const int *edges, int row_stride, int n, int source, int inf, int *dist, int *snapshot) {
    if (!edges || !dist || !snapshot || n <= 0 || row_stride < n || source < 0 || source >= n) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = edges[source * row_stride + i];
        snapshot[i] = dist[i];
    }
    dist[source] = 0;
    snapshot[source] = 0;

    int improvements = 0;
    for (int pass = 0; pass < n - 1; ++pass) {
        int changed = 0;

        for (int u = 0; u < n; ++u) {
            int du = snapshot[u];
            if (du >= inf) {
                continue;
            }

            const int *row = edges + u * row_stride;
            for (int v = 0; v < n; ++v) {
                int w = row[v];
                if (w >= inf) {
                    continue;
                }

                long long cand = (long long)du + (long long)w;
                if (cand > 2147483647LL) cand = 2147483647LL;
                if (cand < -2147483647LL - 1LL) cand = -2147483647LL - 1LL;

                if ((int)cand < dist[v]) {
                    dist[v] = (int)cand;
                    changed = 1;
                    ++improvements;
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            snapshot[i] = dist[i];
        }

        if (!changed) {
            break;
        }
    }

    return improvements;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_padded_dense_graph(const int *edges, int row_stride, int n, int source, int inf, int *dist, int *snapshot)
{
    if (!edges || !dist || !snapshot || n <= 0 || row_stride < n || source < 0 || source >= n) {
        return -1;
    }

    {
        const int *source_row = edges + source * row_stride;
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vinit = __riscv_vle32_v_i32m1(source_row + i, vl);
            __riscv_vse32_v_i32m1(dist + i, vinit, vl);
            __riscv_vse32_v_i32m1(snapshot + i, vinit, vl);
            i += (int)vl;
        }
    }

    dist[source] = 0;
    snapshot[source] = 0;

    int improvements = 0;
    for (int pass = 0; pass < n - 1; ++pass) {
        int changed = 0;

        for (int u = 0; u < n; ++u) {
            int du = snapshot[u];
            if (du >= inf) {
                continue;
            }

            const int *row = edges + u * row_stride;
            for (int v = 0; v < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));
                vint32m1_t vw = __riscv_vle32_v_i32m1(row + v, vl);
                vint32m1_t vdist = __riscv_vle32_v_i32m1(dist + v, vl);

                vbool32_t m_valid = __riscv_vmslt_vx_i32m1_b32(vw, inf, vl);

                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, du, vl);
                if (du > 0) {
                    vbool32_t m_w_pos = __riscv_vmsgt_vx_i32m1_b32(vw, 0, vl);
                    vbool32_t m_sum_neg = __riscv_vmslt_vx_i32m1_b32(vcand, 0, vl);
                    vbool32_t m_over = __riscv_vmand_mm_b32(m_w_pos, m_sum_neg, vl);
                    m_over = __riscv_vmand_mm_b32(m_over, m_valid, vl);
                    vcand = __riscv_vmerge_vxm_i32m1(vcand, 2147483647, m_over, vl);
                } else if (du < 0) {
                    vbool32_t m_w_neg = __riscv_vmslt_vx_i32m1_b32(vw, 0, vl);
                    vbool32_t m_sum_pos = __riscv_vmsgt_vx_i32m1_b32(vcand, 0, vl);
                    vbool32_t m_over = __riscv_vmand_mm_b32(m_w_neg, m_sum_pos, vl);
                    m_over = __riscv_vmand_mm_b32(m_over, m_valid, vl);
                    vcand = __riscv_vmerge_vxm_i32m1(vcand, (-2147483647 - 1), m_over, vl);
                }

                vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
                vbool32_t m_update = __riscv_vmand_mm_b32(m_valid, m_lt, vl);
                size_t updated = __riscv_vcpop_m_b32(m_update, vl);
                if (updated != 0) {
                    changed = 1;
                    improvements += (int)updated;
                }

                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vdist, vcand, m_update, vl);
                __riscv_vse32_v_i32m1(dist + v, vout, vl);
                v += (int)vl;
            }
        }

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(dist + i, vl);
            __riscv_vse32_v_i32m1(snapshot + i, vcur, vl);
            i += (int)vl;
        }

        if (!changed) {
            break;
        }
    }

    return improvements;
}
