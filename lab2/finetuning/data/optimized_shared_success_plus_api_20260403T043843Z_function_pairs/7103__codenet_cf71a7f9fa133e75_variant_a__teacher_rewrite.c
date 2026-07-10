/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7103
 * Dataset record id: teacher::codenet_cf71a7f9fa133e75_variant_a::grounded_direct_v1
 * sample_id: codenet_cf71a7f9fa133e75_variant_a
 * split: val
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
long long prim_like_mst_cost(const int *weights, int n, int *best, int *from, unsigned char *picked) {
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        best[i] = 0x7fffffff;
        from[i] = -1;
        picked[i] = 0;
    }
    best[0] = 0;

    long long total = 0;
    for (int step = 0; step < n; ++step) {
        int u = -1;
        int min_cost = 0x7fffffff;

        for (int v = 0; v < n; ++v) {
            if (!picked[v] && best[v] < min_cost) {
                min_cost = best[v];
                u = v;
            }
        }

        if (u < 0) {
            break;
        }

        picked[u] = 1;
        if (from[u] != -1) {
            total += best[u];
        }

        int row_base = u * n;
        for (int v = 0; v < n; ++v) {
            int edge = weights[row_base + v];
            if (v != u && !picked[v] && edge > 0 && edge < best[v]) {
                best[v] = edge;
                from[v] = u;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prim_like_mst_cost(const int *weights, int n, int *best, int *from, unsigned char *picked)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        vint32m1_t v_neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vuint8mf4_t v_zero8 = __riscv_vmv_v_x_u8mf4(0, vl);
        __riscv_vse32_v_i32m1(best + i, v_inf, vl);
        __riscv_vse32_v_i32m1(from + i, v_neg1, vl);
        __riscv_vse8_v_u8mf4((uint8_t *)(picked + i), v_zero8, vl);
        i += (int)vl;
    }
    best[0] = 0;

    long long total = 0;
    for (int step = 0; step < n; ++step) {
        int u = -1;
        int min_cost = 0x7fffffff;

        const size_t vlc = __riscv_vsetvl_e32m1(8);
        const vint32m1_t vinf = __riscv_vmv_v_x_i32m1(0x7fffffff, vlc);
        vint32m1_t vmin_acc = vinf;

        int v = 0;
        for (; v + (int)vlc <= n; v += (int)vlc) {
            vint32m1_t v_best = __riscv_vle32_v_i32m1(best + v, vlc);
            vuint8mf4_t v_pick = __riscv_vle8_v_u8mf4((const uint8_t *)(picked + v), vlc);
            vbool32_t munpicked = __riscv_vmseq_vx_u8mf4_b32(v_pick, 0, vlc);
            vint32m1_t v_sel = __riscv_vmerge_vvm_i32m1(vinf, v_best, munpicked, vlc);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, v_sel, vlc);
        }

        {
            vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vinf, vlc);
            int32_t part = 0x7fffffff;
            __riscv_vse32_v_i32m1(&part, vred, 1);
            min_cost = (int)part;
        }

        for (; v < n; ++v) {
            if (!picked[v] && best[v] < min_cost) {
                min_cost = best[v];
            }
        }

        if (min_cost == 0x7fffffff) {
            u = -1;
        } else {
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlc);
            v = 0;
            for (; v + (int)vlc <= n; v += (int)vlc) {
                vint32m1_t v_best = __riscv_vle32_v_i32m1(best + v, vlc);
                vuint8mf4_t v_pick = __riscv_vle8_v_u8mf4((const uint8_t *)(picked + v), vlc);
                vbool32_t munpicked = __riscv_vmseq_vx_u8mf4_b32(v_pick, 0, vlc);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v_best, min_cost, vlc);
                vbool32_t mmatch = __riscv_vmand_mm_b32(munpicked, meq, vlc);
                ptrdiff_t first = __riscv_vfirst_m_b32(mmatch, vlc);
                if (first >= 0) {
                    u = v + (int)first;
                    break;
                }
            }
            if (u < 0) {
                for (; v < n; ++v) {
                    if (!picked[v] && best[v] == min_cost) {
                        u = v;
                        break;
                    }
                }
            }
        }

        if (u < 0) {
            break;
        }

        picked[u] = 1;
        if (from[u] != -1) {
            total += (long long)best[u];
        }

        int row_base = u * n;
        const size_t vlc2 = __riscv_vsetvl_e32m1(8);
        const vuint32m1_t vid2 = __riscv_vid_v_u32m1(vlc2);
        const vint32m1_t vu = __riscv_vmv_v_x_i32m1(u, vlc2);

        int v2 = 0;
        for (; v2 + (int)vlc2 <= n; v2 += (int)vlc2) {
            vint32m1_t v_edge = __riscv_vle32_v_i32m1(weights + row_base + v2, vlc2);
            vint32m1_t v_best = __riscv_vle32_v_i32m1(best + v2, vlc2);
            vuint8mf4_t v_pick = __riscv_vle8_v_u8mf4((const uint8_t *)(picked + v2), vlc2);
            vbool32_t munpicked = __riscv_vmseq_vx_u8mf4_b32(v_pick, 0, vlc2);

            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v_edge, 0, vlc2);
            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(v_edge, v_best, vlc2);

            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid2, (uint32_t)v2, vlc2);
            vbool32_t mne_u = __riscv_vmsne_vx_u32m1_b32(vidx, (uint32_t)u, vlc2);

            vbool32_t mupdate = __riscv_vmand_mm_b32(munpicked, mpos, vlc2);
            mupdate = __riscv_vmand_mm_b32(mupdate, mlt, vlc2);
            mupdate = __riscv_vmand_mm_b32(mupdate, mne_u, vlc2);

            __riscv_vse32_v_i32m1_m(mupdate, best + v2, v_edge, vlc2);
            __riscv_vse32_v_i32m1_m(mupdate, from + v2, vu, vlc2);
        }

        for (; v2 < n; ++v2) {
            int edge = weights[row_base + v2];
            if (v2 != u && !picked[v2] && edge > 0 && edge < best[v2]) {
                best[v2] = edge;
                from[v2] = u;
            }
        }
    }

    return total;
}
