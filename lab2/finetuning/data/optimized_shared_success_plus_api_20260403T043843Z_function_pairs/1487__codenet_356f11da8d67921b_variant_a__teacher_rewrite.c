/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1487
 * Dataset record id: teacher::codenet_356f11da8d67921b_variant_a::grounded_direct_v1
 * sample_id: codenet_356f11da8d67921b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int relax_cost_frontier(const int *cost_matrix, int *dist, int n, int stride, int max_rounds) {
    int any_change = 0;
    for (int round = 0; round < max_rounds; ++round) {
        any_change = 0;
        for (int to = 0; to < n; ++to) {
            int best = dist[to];
            for (int from = 0; from < n; ++from) {
                int w = cost_matrix[from * stride + to];
                int src = dist[from];
                if (w >= 0 && src >= 0) {
                    int cand = src + w;
                    if (best < 0 || cand < best) {
                        best = cand;
                    }
                }
            }
            if (best != dist[to]) {
                dist[to] = best;
                any_change = 1;
            }
        }
        if (!any_change) {
            break;
        }
    }
    return any_change;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_cost_frontier(const int *cost_matrix, int *dist, int n, int stride, int max_rounds)
{
    int any_change = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int round = 0; round < max_rounds; ++round) {
        any_change = 0;

        for (int to = 0; to < n; ++to) {
            int best_old = dist[to];
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
            int32_t init_neg = (best_old >= 0) ? -(int32_t)best_old : INT32_MIN;
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(init_neg, vlmax);

            for (int from = 0; from < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - from));

                const int32_t *w_base = (const int32_t *)(cost_matrix + (ptrdiff_t)from * (ptrdiff_t)stride + to);
                vint32m1_t vw = __riscv_vlse32_v_i32m1(w_base, byte_stride, vl);

                const int32_t *src_base = (const int32_t *)(dist + from);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_base, vl);

                vbool32_t mw = __riscv_vmsge_vx_i32m1_b32(vw, 0, vl);
                vbool32_t msrc = __riscv_vmsge_vx_i32m1_b32(vsrc, 0, vl);
                vbool32_t mvalid = __riscv_vmand_mm_b32(mw, msrc, vl);

                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vsrc, vw, vl);
                vint32m1_t vneg = __riscv_vmul_vx_i32m1(vcand, -1, vl);
                vneg = __riscv_vmerge_vxm_i32m1(vneg, INT32_MIN, mvalid, vl);
                vacc = __riscv_vmax_vv_i32m1(vacc, vneg, vl);

                from += (int)vl;
            }

            vint32m1_t vminit = __riscv_vmv_v_x_i32m1(INT32_MIN, vlmax);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vacc, vminit, vlmax);
            int32_t best_neg = __riscv_vmv_x_s_i32m1_i32(vred);
            int best = (best_neg == INT32_MIN) ? -1 : (int)(-best_neg);

            if (best != best_old) {
                dist[to] = best;
                any_change = 1;
            }
        }

        if (!any_change) {
            break;
        }
    }

    return any_change;
}
