/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1664
 * Dataset record id: teacher::codenet_3b552300a9438726_variant_a::grounded_direct_v1
 * sample_id: codenet_3b552300a9438726_variant_a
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
int update_strided_distances(const int *weight, int n, int src, int stride, int inf, int *dist) {
    if (!weight || !dist || n <= 0 || stride <= 0 || src < 0 || src >= n) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        dist[i] = inf;
    }
    dist[src] = 0;

    for (int i = src + 1; i < n; ++i) {
        int best = dist[i];

        if (dist[i - 1] != inf) {
            long long cand = (long long)dist[i - 1] + (long long)weight[i];
            if (cand < best) {
                best = (int)cand;
            }
        }

        if (i - stride >= 0 && dist[i - stride] != inf) {
            long long cand = (long long)dist[i - stride] + (long long)weight[i];
            if (cand < best) {
                best = (int)cand;
            }
        }

        dist[i] = best;
    }

    int best_idx = src;
    int best_val = dist[src];
    for (int i = 0; i < n; ++i) {
        if (dist[i] < best_val) {
            best_val = dist[i];
            best_idx = i;
        }
    }

    return best_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_distances(const int *weight, int n, int src, int stride, int inf, int *dist)
{
    if (!weight || !dist || n <= 0 || stride <= 0 || src < 0 || src >= n) {
        return -1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dist + i), vinf, vl);
        i += (int)vl;
    }
    dist[src] = 0;

    for (int i = src + 1; i < n; ++i) {
        int best = dist[i];
        const int w = weight[i];

        const int d1 = dist[i - 1];
        if (d1 != inf) {
            long long cand = (long long)d1 + (long long)w;
            if (cand < (long long)best) best = (int)cand;
        }

        const int j = i - stride;
        if (j >= 0) {
            const int d2 = dist[j];
            if (d2 != inf) {
                long long cand = (long long)d2 + (long long)w;
                if (cand < (long long)best) best = (int)cand;
            }
        }

        dist[i] = best;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m2();
    vuint64m2_t vid = __riscv_vid_v_u64m2(vlmax);
    vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(~(uint64_t)0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

        vuint64m2_t idx = __riscv_vadd_vx_u64m2(vid, (uint64_t)i, vl);
        vuint32m1_t v = __riscv_vle32_v_u32m1((const uint32_t *)(const void *)(dist + i), vl);
        v = __riscv_vxor_vx_u32m1(v, 0x80000000u, vl);

        vuint64m2_t vhi = __riscv_vzext_vf2_u64m2(v, vl);
        vhi = __riscv_vsll_vx_u64m2(vhi, 32, vl);
        vuint64m2_t vkey = __riscv_vor_vv_u64m2(vhi, idx, vl);

        vbest = __riscv_vminu_vv_u64m2(vbest, vkey, vl);
        i += (int)vl;
    }

    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(~(uint64_t)0, 1);
    vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vbest, vacc, vlmax);
    uint64_t best_key = __riscv_vmv_x_s_u64m1_u64(vred);

    const uint32_t best_idx = (uint32_t)best_key;
    const uint32_t best_bias = (uint32_t)(best_key >> 32);
    const int32_t best_val = (int32_t)(best_bias ^ 0x80000000u);

    return (best_val < dist[src]) ? (int)best_idx : src;
}
