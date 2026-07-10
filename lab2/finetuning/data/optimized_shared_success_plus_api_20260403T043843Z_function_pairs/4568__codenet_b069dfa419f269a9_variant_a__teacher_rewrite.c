/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4568
 * Dataset record id: teacher::codenet_b069dfa419f269a9_variant_a::grounded_direct_v1
 * sample_id: codenet_b069dfa419f269a9_variant_a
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
long long relax_strided_paths(const int *edges, int *dist, int n, int source, int rounds, int step, int inf)
{
    if (!edges || !dist || n <= 0 || source < 0 || source >= n || inf <= 0) {
        return -1;
    }

    if (step < 1) {
        step = 1;
    }
    if (step > n) {
        step = n;
    }
    if (rounds < 1 || rounds > n - 1) {
        rounds = n - 1;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = inf;
    }
    dist[source] = 0;

    for (int r = 0; r < rounds; ++r) {
        int changed = 0;
        for (int phase = 0; phase < step; ++phase) {
            for (int u = 0; u < n; ++u) {
                int du = dist[u];
                if (du >= inf) {
                    continue;
                }

                const int *row = edges + (long long)u * n;
                for (int v = phase; v < n; v += step) {
                    int w = row[v];
                    if (w >= inf || du > inf - w) {
                        continue;
                    }

                    int cand = du + w;
                    if (cand < dist[v]) {
                        dist[v] = cand;
                        changed = 1;
                    }
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    long long reduction = 0;
    for (int i = 0; i < n; ++i) {
        if (dist[i] < inf) {
            reduction += (long long)(i + 1) * dist[i];
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long relax_strided_paths(const int *edges, int *dist, int n, int source, int rounds, int step, int inf)
{
    if (!edges || !dist || n <= 0 || source < 0 || source >= n || inf <= 0) {
        return -1;
    }

    if (step < 1) {
        step = 1;
    }
    if (step > n) {
        step = n;
    }
    if (rounds < 1 || rounds > n - 1) {
        rounds = n - 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dist + i), vinf, vl);
        i += (int)vl;
    }
    dist[source] = 0;

    for (int r = 0; r < rounds; ++r) {
        int changed = 0;

        for (int phase = 0; phase < step; ++phase) {
            int remain = n - phase;
            if (remain <= 0) {
                continue;
            }
            int count = (remain + step - 1) / step;
            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

            for (int u = 0; u < n; ++u) {
                int du = dist[u];
                if (du >= inf) {
                    continue;
                }

                const int32_t *row = (const int32_t *)(edges + (long long)u * n);
                int inf_minus_du = inf - du;

                for (int t = 0; t < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
                    const int32_t *wbase = row + phase + t * step;
                    int32_t *dbase = (int32_t *)(dist + phase + t * step);

                    vint32m1_t vw = __riscv_vlse32_v_i32m1(wbase, byte_stride, vl);
                    vint32m1_t vd = __riscv_vlse32_v_i32m1(dbase, byte_stride, vl);

                    vbool32_t m_w_lt_inf = __riscv_vmslt_vx_i32m1_b32(vw, inf, vl);
                    vbool32_t m_w_le = __riscv_vmsle_vx_i32m1_b32(vw, inf_minus_du, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_w_lt_inf, m_w_le, vl);

                    vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, du, vl);

                    vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vd, vl);
                    vbool32_t m_upd = __riscv_vmand_mm_b32(m_valid, m_lt, vl);
                    if (!changed && (__riscv_vcpop_m_b32(m_upd, vl) != 0)) {
                        changed = 1;
                    }

                    vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vd, vcand, m_upd, vl);
                    __riscv_vsse32_v_i32m1(dbase, byte_stride, vnew, vl);

                    t += (int)vl;
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + i), vl);
        vbool32_t m_finite = __riscv_vmslt_vx_i32m1_b32(vdist, inf, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind32u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vuint64m2_t vind64u = __riscv_vwcvtu_x_x_v_u64m2(vind32u, vl);
        vint64m2_t vind64 = __riscv_vreinterpret_v_u64m2_i64m2(vind64u);

        vint64m2_t vdist64 = __riscv_vwadd_vx_i64m2(vdist, 0, vl);
        vint64m2_t prod = __riscv_vmul_vv_i64m2(vind64, vdist64, vl);
        vint64m2_t z64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(z64, prod, m_finite, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i64m1_i64(red);
}
