/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1028
 * Dataset record id: teacher::codenet_2489fc0068b40187_simple_seed::grounded_direct_v1
 * sample_id: codenet_2489fc0068b40187_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_balanced_min_pair(const int *t, int n, const int *h, int m, int *out_tg, int *out_hg) {
    int tsum = 0;
    int hsum = 0;
    for (int i = 0; i < n; ++i) tsum += t[i];
    for (int j = 0; j < m; ++j) hsum += h[j];
    int minSum = -1;
    int tg = -1;
    int hg = -1;
    int total = n * m;
    for (int idx = 0; idx < total; ++idx) {
        int i = idx / m;
        int j = idx - i * m;
        int ti = t[i];
        int hj = h[j];
        int s = ti + hj;
        if (tsum - ti + hj == hsum - hj + ti && (minSum < 0 || s < minSum)) {
            minSum = s;
            tg = ti;
            hg = hj;
        }
    }
    if (out_tg) *out_tg = tg;
    if (out_hg) *out_hg = hg;
    return minSum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_balanced_min_pair(const int *t, int n, const int *h, int m, int *out_tg, int *out_hg)
{
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t mall = __riscv_vmseq_vv_u32m1_b32(vid, vid, vlmax);

    int tsum = 0;
    {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            const vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)(t + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vt, vlmax);
        }
        for (; i < n; ++i) {
            tsum += t[i];
        }
        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        tsum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    int hsum = 0;
    {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int j = 0;
        for (; j + (int)vlmax <= m; j += (int)vlmax) {
            const vint32m1_t vh = __riscv_vle32_v_i32m1((const int32_t *)(h + j), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vh, vlmax);
        }
        for (; j < m; ++j) {
            hsum += h[j];
        }
        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        hsum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    int minSum = -1;
    int tg = -1;
    int hg = -1;

    const vint32m1_t vint_max = __riscv_vmv_v_x_i32m1(2147483647, vlmax);

    for (int i = 0; i < n; ++i) {
        const int ti = t[i];
        const int32_t bias = (int32_t)(tsum - hsum - (ti + ti));

        vint32m1_t vbest = vint_max;
        vint32m1_t vhbest = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = 0; j < m; j += (int)vlmax) {
            const size_t remaining = (size_t)(m - j);
            vbool32_t m_active = mall;
            vint32m1_t vh;
            if (remaining >= vlmax) {
                vh = __riscv_vle32_v_i32m1((const int32_t *)(h + j), vlmax);
            } else {
                m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                vh = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(h + j), vlmax);
            }

            const vint32m1_t v2h = __riscv_vmul_vx_i32m1(vh, 2, vlmax);
            const vint32m1_t vexpr = __riscv_vadd_vx_i32m1(v2h, bias, vlmax);
            vbool32_t m_match = __riscv_vmseq_vx_i32m1_b32(vexpr, 0, vlmax);
            m_match = __riscv_vmand_mm_b32(m_match, m_active, vlmax);

            const vint32m1_t vs = __riscv_vadd_vx_i32m1(vh, ti, vlmax);
            const vbool32_t m_notmatch = __riscv_vmnot_m_b32(m_match, vlmax);
            const vint32m1_t vsf = __riscv_vmerge_vxm_i32m1(vs, 2147483647, m_notmatch, vlmax);

            const vbool32_t m_improve = __riscv_vmslt_vv_i32m1_b32(vsf, vbest, vlmax);
            vbest = __riscv_vmerge_vvm_i32m1(vbest, vsf, m_improve, vlmax);
            vhbest = __riscv_vmerge_vvm_i32m1(vhbest, vh, m_improve, vlmax);
        }

        const vint32m1_t vminred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vint_max, vlmax);
        const int best_sum = (int)__riscv_vmv_x_s_i32m1_i32(vminred);
        if (best_sum == 2147483647) {
            continue;
        }

        if (minSum < 0 || best_sum < minSum) {
            vbool32_t m_best = __riscv_vmseq_vx_i32m1_b32(vbest, (int32_t)best_sum, vlmax);
            const long idx = __riscv_vfirst_m_b32(m_best, vlmax);
            int best_h = 0;
            if (idx >= 0) {
                const vint32m1_t vsel = __riscv_vslidedown_vx_i32m1(vhbest, (size_t)idx, vlmax);
                best_h = (int)__riscv_vmv_x_s_i32m1_i32(vsel);
            }

            minSum = best_sum;
            tg = ti;
            hg = best_h;
        }
    }

    if (out_tg) *out_tg = tg;
    if (out_hg) *out_hg = hg;
    return minSum;
}
