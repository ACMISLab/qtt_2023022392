/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2533
 * Dataset record id: teacher::codenet_5b3f2e73aecbcf4c_variant_a::grounded_direct_v1
 * sample_id: codenet_5b3f2e73aecbcf4c_variant_a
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
int relax_dense_graph_strided(const int *weights, int n, int ld, int source, int max_rounds, int step, int inf, int *dist) {
    if (!weights || !dist || n <= 0 || ld < n || source < 0 || source >= n) {
        return -1;
    }

    if (step <= 0) {
        step = 1;
    }
    if (max_rounds <= 0) {
        max_rounds = n - 1;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = inf;
    }
    dist[source] = 0;

    for (int round = 0; round < max_rounds; ++round) {
        int changed = 0;

        for (int u = 0; u < n; ++u) {
            int du = dist[u];
            if (du >= inf) {
                continue;
            }

            const int *row = weights + (size_t)u * (size_t)ld;
            for (int offset = 0; offset < step; ++offset) {
                for (int v = offset; v < n; v += step) {
                    int w = row[v];
                    if (w >= inf) {
                        continue;
                    }

                    int candidate = (du > inf - w) ? inf : (du + w);
                    if (candidate < dist[v]) {
                        dist[v] = candidate;
                        changed = 1;
                    }
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    int reachable_sum = 0;
    for (int i = 0; i < n; ++i) {
        if (dist[i] < inf) {
            reachable_sum += dist[i];
        }
    }

    return reachable_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_dense_graph_strided(const int *weights, int n, int ld, int source, int max_rounds, int step, int inf, int *dist)
{
    if (!weights || !dist || n <= 0 || ld < n || source < 0 || source >= n) {
        return -1;
    }

    if (step <= 0) {
        step = 1;
    }
    if (max_rounds <= 0) {
        max_rounds = n - 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf0 = __riscv_vmv_v_x_i32m1(inf, vl);
        __riscv_vse32_v_i32m1(dist + i, vinf0, vl);
        i += (int)vl;
    }
    dist[source] = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vlmax);

    for (int round = 0; round < max_rounds; ++round) {
        vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int u = 0; u < n; ++u) {
            int du = dist[u];
            if (du >= inf) {
                continue;
            }

            int limit = inf - du;
            const int *row = weights + (size_t)u * (size_t)ld;

            for (int offset = 0; offset < step; ++offset) {
                if (offset >= n) {
                    break;
                }

                int count = ((n - 1 - offset) / step) + 1;
                for (int idx = 0; idx < count; idx += (int)vlmax) {
                    int remaining = count - idx;
                    size_t chunk = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
                    vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

                    const int *wptr = row + (size_t)offset + (size_t)idx * (size_t)step;
                    int *dptr = dist + (size_t)offset + (size_t)idx * (size_t)step;

                    vint32m1_t vw = __riscv_vlse32_v_i32m1_m(mvalid, (const int32_t *)wptr, byte_stride, vlmax);
                    vint32m1_t vd = __riscv_vlse32_v_i32m1_m(mvalid, (const int32_t *)dptr, byte_stride, vlmax);

                    vbool32_t mw = __riscv_vmslt_vx_i32m1_b32(vw, inf, vlmax);
                    vbool32_t mover = __riscv_vmsgt_vx_i32m1_b32(vw, limit, vlmax);

                    vint32m1_t vcand_add = __riscv_vadd_vx_i32m1(vw, du, vlmax);
                    vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vcand_add, vinf, mover, vlmax);

                    vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcand, vd, vlmax);
                    vbool32_t mupd = __riscv_vmand_mm_b32(mvalid, __riscv_vmand_mm_b32(mw, mlt, vlmax), vlmax);

                    vint32m1_t vnewd = __riscv_vmerge_vvm_i32m1(vd, vcand, mupd, vlmax);
                    __riscv_vsse32_v_i32m1_m(mvalid, (int32_t *)dptr, byte_stride, vnewd, vlmax);

                    vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, mupd, vlmax);
                    vchg = __riscv_vor_vv_i32m1(vchg, vincr, vlmax);
                }
            }
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vchg, vzero, vlmax);
        int32_t lane0[1];
        __riscv_vse32_v_i32m1(lane0, vred, 1);
        if (lane0[0] == 0) {
            break;
        }
    }

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        size_t chunk = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

        vint32m1_t vd = __riscv_vle32_v_i32m1_m(mvalid, (const int32_t *)(dist + i), vlmax);
        vbool32_t mreach = __riscv_vmslt_vx_i32m1_b32(vd, inf, vlmax);
        mreach = __riscv_vmand_mm_b32(mvalid, mreach, vlmax);

        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vd, mreach, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return out[0];
}
