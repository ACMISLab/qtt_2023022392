/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1694
 * Dataset record id: teacher::codenet_3c3bdc2dd32e5329_variant_a::grounded_direct_v1
 * sample_id: codenet_3c3bdc2dd32e5329_variant_a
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
int build_adjacency_sampled_min(int v_count,
                                const int *src,
                                const int *dst,
                                const int *w,
                                int edge_count,
                                int *adj,
                                int *sampled_min,
                                int stride)
{
    const int inf = 0x3f3f3f3f;
    if (v_count <= 0 || stride <= 0) {
        return 0;
    }

    int total = v_count * v_count;
    for (int idx = 0; idx < total; ++idx) {
        adj[idx] = inf;
    }

    for (int i = 0; i < v_count; ++i) {
        adj[i * v_count + i] = 0;
    }

    for (int e = 0; e < edge_count; ++e) {
        int u = src[e];
        int v = dst[e];
        int ww = w[e];
        if ((unsigned)u < (unsigned)v_count && (unsigned)v < (unsigned)v_count) {
            int pos = u * v_count + v;
            if (ww < adj[pos]) {
                adj[pos] = ww;
            }
        }
    }

    int valid_rows = 0;
    for (int i = 0; i < v_count; ++i) {
        int best = inf;
        int base = i * v_count;
        for (int j = 0; j < v_count; j += stride) {
            int val = adj[base + j];
            if (j != i && val < best) {
                best = val;
            }
        }
        if (best == inf) {
            sampled_min[i] = -1;
        } else {
            sampled_min[i] = best;
            ++valid_rows;
        }
    }

    return valid_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_adjacency_sampled_min(int v_count, const int *src, const int *dst, const int *w, int edge_count, int *adj, int *sampled_min, int stride)
{
    const int inf = 0x3f3f3f3f;
    if (v_count <= 0 || stride <= 0) {
        return 0;
    }

    int total = v_count * v_count;
    for (int idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
        __riscv_vse32_v_i32m1(adj + idx, vinf, vl);
        idx += (int)vl;
    }

    for (int i = 0; i < v_count; ++i) {
        adj[i * v_count + i] = 0;
    }

    for (int e = 0; e < edge_count; ++e) {
        int u = src[e];
        int v = dst[e];
        int ww = w[e];
        if ((unsigned)u < (unsigned)v_count && (unsigned)v < (unsigned)v_count) {
            int pos = u * v_count + v;
            if (ww < adj[pos]) {
                adj[pos] = ww;
            }
        }
    }

    int valid_rows = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < v_count; ++i) {
        int base = i * v_count;
        int sample_count = (v_count + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)sample_count);

        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
        vint32m1_t vbest = vinf;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        int s = 0;

        while (s < sample_count) {
            int remaining = sample_count - s;
            vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

            const int *p = adj + base + s * stride;
            vint32m1_t vvals = __riscv_vlse32_v_i32m1_m(mactive, p, byte_stride, vl);
            vvals = __riscv_vmerge_vvm_i32m1(vinf, vvals, mactive, vl);

            vuint32m1_t vsamp = __riscv_vadd_vx_u32m1(vid, (uint32_t)s, vl);
            vuint32m1_t vcol = __riscv_vmul_vx_u32m1(vsamp, (uint32_t)stride, vl);
            vbool32_t mdiag = __riscv_vmseq_vx_u32m1_b32(vcol, (uint32_t)i, vl);
            vvals = __riscv_vmerge_vvm_i32m1(vvals, vinf, mdiag, vl);

            vbest = __riscv_vmin_vv_i32m1(vbest, vvals, vl);
            s += (int)vl;
        }

        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinf, vl);
        int best = __riscv_vmv_x_s_i32m1_i32(vred);

        if (best == inf) {
            sampled_min[i] = -1;
        } else {
            sampled_min[i] = best;
            ++valid_rows;
        }
    }

    return valid_rows;
}
