/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3991
 * Dataset record id: teacher::codenet_99413bb47c26f892_variant_a::grounded_direct_v1
 * sample_id: codenet_99413bb47c26f892_variant_a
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
int relax_paths_with_sampling(int *dist, int n, int unreachable, int stride) {
    int updates = 0;
    if (n <= 0) return 0;

    int step = stride > 0 ? stride : 1;

    for (int k = 0; k < n; ++k) {
        int kbase = k * n;
        for (int i = 0; i < n; ++i) {
            int ibase = i * n;
            int dik = dist[ibase + k];
            if (dik >= unreachable) continue;

            for (int j = 0; j < n; ++j) {
                int dkj = dist[kbase + j];
                if (dkj >= unreachable) continue;
                if (dik > unreachable - dkj) continue;

                int idx = ibase + j;
                int cand = dik + dkj;
                if (cand < dist[idx]) {
                    dist[idx] = cand;
                    ++updates;
                }
            }

            int sampled_min = unreachable;
            for (int j = 0; j < n; j += step) {
                int v = dist[ibase + j];
                if (v < sampled_min) sampled_min = v;
            }

            int diag = ibase + i;
            if (sampled_min < dist[diag]) {
                dist[diag] = sampled_min;
                ++updates;
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_paths_with_sampling(int *dist, int n, int unreachable, int stride)
{
    int updates = 0;
    if (n <= 0) {
        return 0;
    }

    int step = stride > 0 ? stride : 1;
    ptrdiff_t sample_byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    for (int k = 0; k < n; ++k) {
        int kbase = k * n;
        for (int i = 0; i < n; ++i) {
            int ibase = i * n;
            int dik = dist[ibase + k];
            if (dik >= unreachable) {
                continue;
            }
            int limit = unreachable - dik;

            vint32m1_t upd_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

                vint32m1_t v_dkj = __riscv_vle32_v_i32m1((const int32_t *)(dist + kbase + j), vl);
                vbool32_t m_ok = __riscv_vmslt_vx_i32m1_b32(v_dkj, unreachable, vl);
                m_ok = __riscv_vmand_mm_b32(m_ok, __riscv_vmsle_vx_i32m1_b32(v_dkj, limit, vl), vl);

                vint32m1_t v_old = __riscv_vle32_v_i32m1((const int32_t *)(dist + ibase + j), vl);
                vint32m1_t v_cand = __riscv_vadd_vx_i32m1(v_dkj, (int32_t)dik, vl);

                vbool32_t m_upd = __riscv_vmand_mm_b32(m_ok, __riscv_vmslt_vv_i32m1_b32(v_cand, v_old, vl), vl);
                __riscv_vse32_v_i32m1_m(m_upd, (int32_t *)(dist + ibase + j), v_cand, vl);

                vint32m1_t inc = __riscv_vmv_v_x_i32m1(0, vl);
                inc = __riscv_vmerge_vxm_i32m1(inc, 1, m_upd, vl);
                upd_acc = __riscv_vadd_vv_i32m1(upd_acc, inc, vl);

                j += (int)vl;
            }

            vint32m1_t upd_red =
                __riscv_vredsum_vs_i32m1_i32m1(upd_acc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
            int32_t upd_cnt;
            __riscv_vse32_v_i32m1(&upd_cnt, upd_red, 1);
            updates += (int)upd_cnt;

            int count = (n + step - 1) / step;
            vint32m1_t min_acc = __riscv_vmv_v_x_i32m1((int32_t)unreachable, vlmax);
            for (int t = 0; t < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
                vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(dist + ibase + t * step), sample_byte_stride, vl);
                min_acc = __riscv_vmin_vv_i32m1(min_acc, vs, vl);
                t += (int)vl;
            }

            vint32m1_t min_red =
                __riscv_vredmin_vs_i32m1_i32m1(min_acc, __riscv_vmv_v_x_i32m1((int32_t)unreachable, 1), vlmax);
            int32_t sampled_min;
            __riscv_vse32_v_i32m1(&sampled_min, min_red, 1);

            int diag = ibase + i;
            if (sampled_min < dist[diag]) {
                dist[diag] = sampled_min;
                ++updates;
            }
        }
    }

    return updates;
}
