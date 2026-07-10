/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6131
 * Dataset record id: teacher::codenet_7fd65bbd634fcdbf_variant_a::whitelist_strict_v1
 * sample_id: codenet_7fd65bbd634fcdbf_variant_a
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
int compute_stride_path_costs(const int *node_cost, int n, int src, int max_step, int *dist, int *visited, int *weighted_sum) {
    const int INF = 0x3f3f3f3f;
    if (!node_cost || !dist || !visited || n <= 0 || src < 0 || src >= n || max_step <= 0) {
        if (weighted_sum) {
            *weighted_sum = 0;
        }
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = INF;
        visited[i] = 0;
    }
    dist[src] = 0;

    for (int round = 0; round < n; ++round) {
        int u = -1;
        int best = INF;
        for (int i = 0; i < n; ++i) {
            if (!visited[i] && dist[i] < best) {
                best = dist[i];
                u = i;
            }
        }
        if (u < 0) {
            break;
        }

        visited[u] = 1;
        int left = u - max_step;
        int right = u + max_step;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        for (int v = left; v <= right; ++v) {
            if (v == u || visited[v]) {
                continue;
            }

            int step = v > u ? (v - u) : (u - v);
            int w = node_cost[v];
            if (w < 0) {
                w = 0;
            }
            if (w > INF - step) {
                w = INF;
            } else {
                w += step;
            }

            if (dist[u] <= INF - w) {
                int cand = dist[u] + w;
                if (cand < dist[v]) {
                    dist[v] = cand;
                }
            }
        }
    }

    int reached = 0;
    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        if (dist[i] < INF) {
            ++reached;
            acc += (long long)dist[i] * (i + 1);
        }
    }

    if (weighted_sum) {
        if (acc > 2147483647LL) {
            *weighted_sum = 2147483647;
        } else if (acc < (-2147483647LL - 1LL)) {
            *weighted_sum = (-2147483647 - 1);
        } else {
            *weighted_sum = (int)acc;
        }
    }

    return reached;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_stride_path_costs(const int *node_cost, int n, int src, int max_step, int *dist, int *visited, int *weighted_sum)
{
    const int INF = 0x3f3f3f3f;
    if (!node_cost || !dist || !visited || n <= 0 || src < 0 || src >= n || max_step <= 0) {
        if (weighted_sum) {
            *weighted_sum = 0;
        }
        return -1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dist + i, vinf, vl);
        __riscv_vse32_v_i32m1(visited + i, vzero, vl);
        i += (int)vl;
    }
    dist[src] = 0;

    for (int round = 0; round < n; ++round) {
        int u = -1;
        int best = INF;
        for (int i = 0; i < n; ++i) {
            if (!visited[i] && dist[i] < best) {
                best = dist[i];
                u = i;
            }
        }
        if (u < 0) {
            break;
        }

        visited[u] = 1;
        int left = u - max_step;
        int right = u + max_step;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        const int du = dist[u];
        for (int v = left; v <= right; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right - v + 1));

            vint32m1_t vcost = __riscv_vle32_v_i32m1(node_cost + v, vl);
            vint32m1_t vvis = __riscv_vle32_v_i32m1(visited + v, vl);
            vint32m1_t vdist = __riscv_vle32_v_i32m1(dist + v, vl);

            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
            vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, v, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vidx, u, vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
            vint32m1_t vx = __riscv_vxor_vv_i32m1(vdiff, vsign, vl);
            vint32m1_t vstep = __riscv_vsub_vv_i32m1(vx, vsign, vl);

            vint32m1_t vw = __riscv_vmax_vx_i32m1(vcost, 0, vl);

            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
            vint32m1_t vinf_minus_step = __riscv_vsub_vv_i32m1(vinf, vstep, vl);
            vbool32_t msat = __riscv_vmsgt_vv_i32m1_b32(vw, vinf_minus_step, vl);
            vint32m1_t vw_plus_step = __riscv_vadd_vv_i32m1(vw, vstep, vl);
            vint32m1_t vw_eff = __riscv_vmerge_vxm_i32m1(vw_plus_step, INF, msat, vl);

            vint32m1_t vinf_minus_w = __riscv_vsub_vv_i32m1(vinf, vw_eff, vl);
            vbool32_t mdu_ok = __riscv_vmsge_vx_i32m1_b32(vinf_minus_w, du, vl);

            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw_eff, du, vl);
            vbool32_t mcand_better = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
            vbool32_t mnot_visited = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

            vbool32_t mupdate = __riscv_vmand_mm_b32(mnot_visited, mdu_ok, vl);
            mupdate = __riscv_vmand_mm_b32(mupdate, mcand_better, vl);
            __riscv_vse32_v_i32m1_m(mupdate, dist + v, vcand, vl);

            v += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vdist = __riscv_vle32_v_i32m1(dist + i, vl);
        vbool32_t mreached = __riscv_vmslt_vx_i32m1_b32(vdist, INF, vl);
        vbool32_t mno = __riscv_vmnot_m_b32(mreached, vl);

        vint32m1_t vdist0 = __riscv_vmerge_vxm_i32m1(vdist, 0, mno, vl);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, i + 1, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vz, 1, mreached, vl);
        vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdist0, vidx, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

        i += (int)vl;
    }

    vint32m1_t vcount_sum =
        __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int reached = __riscv_vmv_x_s_i32m1_i32(vcount_sum);

    vint64m1_t vacc_sum =
        __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    long long acc = __riscv_vmv_x_s_i64m1_i64(vacc_sum);

    if (weighted_sum) {
        if (acc > 2147483647LL) {
            *weighted_sum = 2147483647;
        } else if (acc < (-2147483647LL - 1LL)) {
            *weighted_sum = (-2147483647 - 1);
        } else {
            *weighted_sum = (int)acc;
        }
    }

    return reached;
}
