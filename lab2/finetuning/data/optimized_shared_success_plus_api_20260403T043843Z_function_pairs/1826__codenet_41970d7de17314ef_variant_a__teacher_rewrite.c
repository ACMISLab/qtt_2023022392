/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1826
 * Dataset record id: teacher::codenet_41970d7de17314ef_variant_a::grounded_direct_v1
 * sample_id: codenet_41970d7de17314ef_variant_a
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
int accumulate_stepwise_agreement(const int *x, const int *y, int n, int step, int bins)
{
    int freq_x[16] = {0};
    int freq_y[16] = {0};
    int reward = 0;
    int overlap = 0;

    if (n <= 0 || step <= 0) {
        return 0;
    }

    if (bins < 1) {
        bins = 1;
    } else if (bins > 16) {
        bins = 16;
    }

    for (int i = 0; i < n; ++i) {
        int xv = *(x + i * step);
        int yv = *(y + i * step);
        int diff = xv - yv;

        if (xv >= 0 && xv < bins) {
            freq_x[xv] += 1;
        }
        if (yv >= 0 && yv < bins) {
            freq_y[yv] += 1;
        }

        if (diff < 0) {
            diff = -diff;
        }

        if (diff <= 1) {
            reward += 2;
        } else if (diff <= 3) {
            reward += 1;
        } else {
            reward -= (diff >> 2);
        }

        if ((i & 1) == 0 && xv > yv) {
            reward += 1;
        }
    }

    for (int k = 0; k < bins; ++k) {
        overlap += (freq_x[k] < freq_y[k]) ? freq_x[k] : freq_y[k];
    }

    return overlap + reward;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stepwise_agreement(const int *x, const int *y, int n, int step, int bins)
{
    int freq_x[16] = {0};
    int freq_y[16] = {0};
    int overlap = 0;

    if (n <= 0 || step <= 0) {
        return 0;
    }

    if (bins < 1) {
        bins = 1;
    } else if (bins > 16) {
        bins = 16;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vreward_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *x_base = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)step);
        const int32_t *y_base = (const int32_t *)(y + (ptrdiff_t)i * (ptrdiff_t)step);

        vint32m1_t vx = __riscv_vlse32_v_i32m1(x_base, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(y_base, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vx, vy, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vl);
        vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vdiff_neg, m_neg, vl);

        vint32m1_t vterm = __riscv_vsra_vx_i32m1(vdiff, 2, vl);
        vterm = __riscv_vneg_v_i32m1(vterm, vl);

        vbool32_t m_le3 = __riscv_vmsle_vx_i32m1_b32(vdiff, 3, vl);
        vterm = __riscv_vmerge_vxm_i32m1(vterm, 1, m_le3, vl);
        vbool32_t m_le1 = __riscv_vmsle_vx_i32m1_b32(vdiff, 1, vl);
        vterm = __riscv_vmerge_vxm_i32m1(vterm, 2, m_le1, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vlane_par = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t m_even_idx = __riscv_vmseq_vx_u32m1_b32(vlane_par, (unsigned)(i & 1), vl);

        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vx, vy, vl);
        vbool32_t m_bonus = __riscv_vmand_mm_b32(m_even_idx, m_gt, vl);
        vint32m1_t vbonus = __riscv_vmv_v_x_i32m1(0, vl);
        vbonus = __riscv_vmerge_vxm_i32m1(vbonus, 1, m_bonus, vl);
        vterm = __riscv_vadd_vv_i32m1(vterm, vbonus, vl);

        vreward_acc = __riscv_vadd_vv_i32m1(vreward_acc, vterm, vl);

        for (int k = 0; k < bins; ++k) {
            vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vx, k, vl);
            vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vy, k, vl);
            freq_x[k] += (int)__riscv_vcpop_m_b32(mx, vl);
            freq_y[k] += (int)__riscv_vcpop_m_b32(my, vl);
        }

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vreward_acc, vzero, vlmax);
    int reward = __riscv_vmv_x_s_i32m1_i32(vred);

    for (int k = 0; k < bins; ++k) {
        overlap += (freq_x[k] < freq_y[k]) ? freq_x[k] : freq_y[k];
    }

    return overlap + reward;
}
