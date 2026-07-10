/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4366
 * Dataset record id: teacher::codenet_a828bc79b22feb38_variant_a::grounded_direct_v1
 * sample_id: codenet_a828bc79b22feb38_variant_a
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
int shortest_path_stride(const int *adj, int n, int source, int stride, int inf, int *dist, int *prev, unsigned char *finalized) {
    if (!adj || !dist || !prev || !finalized || n <= 0 || source < 0 || source >= n) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    } else if (stride > n) {
        stride = n;
    }

    int i = 0;
    while (i < n) {
        dist[i] = inf;
        prev[i] = -1;
        finalized[i] = 0;
        i++;
    }
    dist[source] = 0;

    int settled = 0;
    while (settled < n) {
        int best = -1;
        int best_val = inf;

        int base = 0;
        while (base < stride) {
            int idx = base;
            while (idx < n) {
                if (!finalized[idx] && dist[idx] < best_val) {
                    best_val = dist[idx];
                    best = idx;
                }
                idx += stride;
            }
            base++;
        }

        if (best < 0 || best_val == inf) {
            break;
        }

        finalized[best] = 1;
        settled++;

        const int *row = adj + best * n;
        int j = 0;
        while (j < n) {
            int w = row[j];
            if (w >= 0 && !finalized[j]) {
                int cand = (best_val > inf - w) ? inf : (best_val + w);
                if (cand < dist[j]) {
                    dist[j] = cand;
                    prev[j] = best;
                }
            }
            j++;
        }
    }

    return settled;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shortest_path_stride(const int *adj, int n, int source, int stride, int inf, int *dist, int *prev, unsigned char *finalized)
{
    if (!adj || !dist || !prev || !finalized || n <= 0 || source < 0 || source >= n) {
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    } else if (stride > n) {
        stride = n;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(dist + i, vinf, vl);
        __riscv_vse32_v_i32m1(prev + i, vneg1, vl);
        i += (int)vl;
    }
    for (int i = 0; i < n; ++i) {
        finalized[i] = 0;
    }
    dist[source] = 0;

    int settled = 0;
    while (settled < n) {
        int best = -1;
        int best_val = inf;

        int base = 0;
        while (base < stride) {
            int idx = base;
            while (idx < n) {
                if (!finalized[idx] && dist[idx] < best_val) {
                    best_val = dist[idx];
                    best = idx;
                }
                idx += stride;
            }
            base++;
        }

        if (best < 0 || best_val == inf) {
            break;
        }

        finalized[best] = 1;
        settled++;

        const int *row = adj + best * n;
        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vw = __riscv_vle32_v_i32m1(row + j, vl);
            vint32m1_t vdist = __riscv_vle32_v_i32m1(dist + j, vl);

            vbool32_t m_wneg = __riscv_vmslt_vx_i32m1_b32(vw, 0, vl);
            vint32m1_t vbest = __riscv_vmv_v_x_i32m1(best_val, vl);
            vint32m1_t vcand = __riscv_vadd_vv_i32m1(vbest, vw, vl);

            vcand = __riscv_vmerge_vxm_i32m1(vcand, inf, m_wneg, vl);

            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
            vint32m1_t vinf_minus_w = __riscv_vsub_vv_i32m1(vinf, vw, vl);
            vbool32_t m_over = __riscv_vmslt_vx_i32m1_b32(vinf_minus_w, best_val, vl);
            vcand = __riscv_vmerge_vxm_i32m1(vcand, inf, m_over, vl);

            vbool32_t m_upd = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
            __riscv_vse32_v_i32m1_m(m_upd, dist + j, vcand, vl);

            vint32m1_t vbest_idx = __riscv_vmv_v_x_i32m1(best, vl);
            __riscv_vse32_v_i32m1_m(m_upd, prev + j, vbest_idx, vl);

            j += (int)vl;
        }
    }

    return settled;
}
