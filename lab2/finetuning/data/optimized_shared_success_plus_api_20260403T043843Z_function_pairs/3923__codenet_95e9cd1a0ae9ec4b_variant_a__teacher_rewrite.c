/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3923
 * Dataset record id: teacher::codenet_95e9cd1a0ae9ec4b_variant_a::grounded_direct_v1
 * sample_id: codenet_95e9cd1a0ae9ec4b_variant_a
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
int best_monotone_stride_score(const int *a, int n, int stride, int flag, int *dp)
{
    if (!a || !dp || n <= 0 || stride <= 0) {
        return 0;
    }

    int best = 0;
    for (int i = 0; i < n; ++i) {
        const int *pi = a + i * stride;
        int ai = *pi;
        dp[i] = 1;

        for (int j = 0; j < i; ++j) {
            const int *pj = a + j * stride;
            int aj = *pj;
            int allow = (!flag && aj < ai) || (flag && aj >= ai);

            if (allow) {
                int gap = ai - aj;
                if (gap < 0) {
                    gap = -gap;
                }

                int candidate = dp[j] + 1 + (gap / 8);
                if ((i - j) > 6) {
                    candidate -= 1;
                }
                if (candidate > dp[i]) {
                    dp[i] = candidate;
                }
            }
        }

        if (dp[i] > best) {
            best = dp[i];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_monotone_stride_score(const int *a, int n, int stride, int flag, int *dp)
{
    if (!a || !dp || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int best = 0;

    for (int i = 0; i < n; ++i) {
        int ai = a[i * stride];
        int dpi = 1;

        if (i > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)i);
            vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

            int penalty_end = i - 6;
            if (penalty_end < 0) {
                penalty_end = 0;
            } else if (penalty_end > i) {
                penalty_end = i;
            }

            for (int j = 0; j < penalty_end; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(penalty_end - j));

                vint32m1_t vaj = __riscv_vlse32_v_i32m1(a + (ptrdiff_t)j * stride, byte_stride, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vaj, ai, vl);
                vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vbool32_t allow = flag ? __riscv_vmnot_m_b32(m_lt0, vl) : m_lt0;

                vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                vint32m1_t vgap = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
                vint32m1_t vgap8 = __riscv_vsra_vx_i32m1(vgap, 3, vl);
                vint32m1_t vdpj = __riscv_vle32_v_i32m1(dp + j, vl);

                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdpj, vgap8, vl);
                vbool32_t disallow = __riscv_vmnot_m_b32(allow, vl);
                vcand = __riscv_vmerge_vxm_i32m1(vcand, 0, disallow, vl);
                vbest = __riscv_vmax_vv_i32m1_tu(vbest, vbest, vcand, vl);

                j += (int)vl;
            }

            for (int j = penalty_end; j < i; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j));

                vint32m1_t vaj = __riscv_vlse32_v_i32m1(a + (ptrdiff_t)j * stride, byte_stride, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vaj, ai, vl);
                vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vbool32_t allow = flag ? __riscv_vmnot_m_b32(m_lt0, vl) : m_lt0;

                vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                vint32m1_t vgap = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
                vint32m1_t vgap8 = __riscv_vsra_vx_i32m1(vgap, 3, vl);
                vint32m1_t vdpj = __riscv_vle32_v_i32m1(dp + j, vl);

                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdpj, vgap8, vl);
                vcand = __riscv_vadd_vx_i32m1(vcand, 1, vl);
                vbool32_t disallow = __riscv_vmnot_m_b32(allow, vl);
                vcand = __riscv_vmerge_vxm_i32m1(vcand, 0, disallow, vl);
                vbest = __riscv_vmax_vv_i32m1_tu(vbest, vbest, vcand, vl);

                j += (int)vl;
            }

            vint32m1_t vred_init = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vred_init, vlmax);
            int maxcand = __riscv_vmv_x_s_i32m1_i32(vred);
            if (maxcand > dpi) {
                dpi = maxcand;
            }
        }

        dp[i] = dpi;
        if (dpi > best) {
            best = dpi;
        }
    }

    return best;
}
