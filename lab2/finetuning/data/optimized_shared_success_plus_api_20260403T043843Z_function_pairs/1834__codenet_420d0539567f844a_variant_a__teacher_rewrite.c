/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1834
 * Dataset record id: teacher::codenet_420d0539567f844a_variant_a::grounded_direct_v1
 * sample_id: codenet_420d0539567f844a_variant_a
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
int refine_stride_costs(const int *weights, int n, int stride, int rounds, int *locked, int *cost, int *parent)
{
    if (weights == 0 || locked == 0 || cost == 0 || parent == 0 || n <= 0 || stride <= 0 || rounds <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        locked[i] = 0;
        cost[i] = weights[i];
        parent[i] = -1;
        i++;
    }

    int remaining = rounds;
    if (remaining > n) {
        remaining = n;
    }

    int chosen = 0;
    while (remaining > 0) {
        int u = -1;
        int best = 0;

        i = 0;
        while (i < n) {
            if (locked[i] == 0) {
                if (u < 0 || cost[i] < best) {
                    u = i;
                    best = cost[i];
                }
            }
            i++;
        }

        if (u < 0) {
            break;
        }

        locked[u] = 1;
        chosen++;
        remaining--;

        int j = u - stride;
        if (j >= 0 && locked[j] == 0) {
            int cand = best + weights[j];
            if (cand < cost[j]) {
                cost[j] = cand;
                parent[j] = u;
            }
        }

        j = u + stride;
        if (j < n && locked[j] == 0) {
            int cand = best + weights[j];
            if (cand < cost[j]) {
                cost[j] = cand;
                parent[j] = u;
            }
        }

        int lane = u % stride;
        j = lane;
        while (j < n) {
            if (locked[j] == 0) {
                int dist = j - u;
                if (dist < 0) {
                    dist = -dist;
                }
                int cand = best + weights[j] + dist / stride;
                if (cand < cost[j]) {
                    cost[j] = cand;
                    parent[j] = u;
                }
            }
            j += stride;
        }
    }

    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_stride_costs(const int *weights, int n, int stride, int rounds, int *locked, int *cost, int *parent)
{
    if (weights == 0 || locked == 0 || cost == 0 || parent == 0 || n <= 0 || stride <= 0 || rounds <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vweights = __riscv_vle32_v_i32m1((const int32_t *)(weights + i), vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(locked + i), vzero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(cost + i), vweights, vl);
        __riscv_vse32_v_i32m1((int32_t *)(parent + i), vneg1, vl);
        i += (int)vl;
    }

    int remaining = rounds;
    if (remaining > n) {
        remaining = n;
    }

    int chosen = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (remaining > 0) {
        int u = -1;
        int best = 0;

        i = 0;
        while (i < n) {
            if (locked[i] == 0) {
                if (u < 0 || cost[i] < best) {
                    u = i;
                    best = cost[i];
                }
            }
            i++;
        }

        if (u < 0) {
            break;
        }

        locked[u] = 1;
        chosen++;
        remaining--;

        int j = u - stride;
        if (j >= 0 && locked[j] == 0) {
            int cand = best + weights[j];
            if (cand < cost[j]) {
                cost[j] = cand;
                parent[j] = u;
            }
        }

        j = u + stride;
        if (j < n && locked[j] == 0) {
            int cand = best + weights[j];
            if (cand < cost[j]) {
                cost[j] = cand;
                parent[j] = u;
            }
        }

        int lane = u % stride;
        int count = (n - 1 - lane) / stride + 1;
        int u_pos = (u - lane) / stride;

        int k = 0;
        while (k < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            int base_index = lane + k * stride;

            vint32m1_t vweights = __riscv_vlse32_v_i32m1((const int32_t *)(weights + base_index), byte_stride, vl);
            vint32m1_t vcost = __riscv_vlse32_v_i32m1((const int32_t *)(cost + base_index), byte_stride, vl);
            vint32m1_t vlocked = __riscv_vlse32_v_i32m1((const int32_t *)(locked + base_index), byte_stride, vl);

            vbool32_t m_unlocked = __riscv_vmseq_vx_i32m1_b32(vlocked, 0, vl);

            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vpos = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid_u), k, vl);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vpos, u_pos, vl);
            vint32m1_t vabsdiff = __riscv_vmax_vv_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), vl);

            vint32m1_t vcand = __riscv_vadd_vv_i32m1(__riscv_vadd_vx_i32m1(vweights, best, vl), vabsdiff, vl);
            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vcost, vl);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_unlocked, m_lt, vl);

            __riscv_vsse32_v_i32m1_m(m_upd, (int32_t *)(cost + base_index), byte_stride, vcand, vl);
            __riscv_vsse32_v_i32m1_m(m_upd, (int32_t *)(parent + base_index), byte_stride, __riscv_vmv_v_x_i32m1(u, vl), vl);

            k += (int)vl;
        }
    }

    return chosen;
}
