/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0482
 * Dataset record id: teacher::codenet_0dd724f7be24f6b8_variant_a::grounded_direct_v1
 * sample_id: codenet_0dd724f7be24f6b8_variant_a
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
int relax_strided_costs(const int *mat, int n, int row_stride, int source,
                        int *dist, int *queue, int queue_cap,
                        unsigned char *in_queue, int *visit_order)
{
    int i;
    int head = 0;
    int tail = 0;
    int qsize = 0;
    int visited = 0;

    if (n <= 0 || row_stride < n || source < 0 || source >= n || queue_cap <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        in_queue[i] = 0;
    }

    queue[tail] = source;
    tail = (tail + 1 == queue_cap) ? 0 : tail + 1;
    qsize = 1;
    in_queue[source] = 1;

    while (qsize > 0) {
        int u = queue[head];
        const int *row = mat + (long long)u * row_stride;
        int v = 0;

        head = (head + 1 == queue_cap) ? 0 : head + 1;
        --qsize;
        in_queue[u] = 0;
        visit_order[visited++] = u;

        while (v < n) {
            int w = row[v];
            if (w > 0) {
                long long cand = (long long)dist[u] + (long long)w;
                if (cand < -2147483648LL) {
                    cand = -2147483648LL;
                } else if (cand > 2147483647LL) {
                    cand = 2147483647LL;
                }

                if (cand < (long long)dist[v]) {
                    dist[v] = (int)cand;
                    if (!in_queue[v] && qsize < queue_cap) {
                        queue[tail] = v;
                        tail = (tail + 1 == queue_cap) ? 0 : tail + 1;
                        ++qsize;
                        in_queue[v] = 1;
                    }
                }
            }
            ++v;
        }
    }

    return visited;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_strided_costs(const int *mat, int n, int row_stride, int source, int *dist, int *queue, int queue_cap, unsigned char *in_queue, int *visit_order)
{
    int i;
    int head = 0;
    int tail = 0;
    int qsize = 0;
    int visited = 0;

    if (n <= 0 || row_stride < n || source < 0 || source >= n || queue_cap <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        in_queue[i] = 0;
    }

    queue[tail] = source;
    tail = (tail + 1 == queue_cap) ? 0 : tail + 1;
    qsize = 1;
    in_queue[source] = 1;

    while (qsize > 0) {
        int u = queue[head];
        const int *row = mat + (long long)u * row_stride;
        int v = 0;
        const int du = dist[u];

        head = (head + 1 == queue_cap) ? 0 : head + 1;
        --qsize;
        in_queue[u] = 0;
        visit_order[visited++] = u;

        while (v < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));

            vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(row + v), vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vw, 0, vl);
            if (__riscv_vcpop_m_b32(m_pos, vl) == 0) {
                v += (int)vl;
                continue;
            }

            vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + v), vl);

            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, du, vl);
            if (du > 0) {
                vbool32_t m_over = __riscv_vmslt_vx_i32m1_b32(vcand, 0, vl);
                vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
                vcand = __riscv_vmerge_vvm_i32m1(vcand, vmax, m_over, vl);
            }

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_pos, m_lt, vl);
            if (__riscv_vcpop_m_b32(m_upd, vl) != 0) {
                vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vdist, vcand, m_upd, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dist + v), vnew, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t m = m_upd;
                for (;;) {
                    long idx_lane = __riscv_vfirst_m_b32(m, vl);
                    if (idx_lane < 0) {
                        break;
                    }
                    int idx = v + (int)idx_lane;
                    if (!in_queue[idx] && qsize < queue_cap) {
                        queue[tail] = idx;
                        tail = (tail + 1 == queue_cap) ? 0 : tail + 1;
                        ++qsize;
                        in_queue[idx] = 1;
                    }
                    vbool32_t midx = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)idx_lane, vl);
                    m = __riscv_vmandn_mm_b32(m, midx, vl);
                }
            }

            v += (int)vl;
        }
    }

    return visited;
}
