/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1975
 * Dataset record id: teacher::codenet_476b58191b45e116_variant_a::grounded_direct_v1
 * sample_id: codenet_476b58191b45e116_variant_a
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
int find_partition_pattern(const int *a, int n, int stride, int tolerance) {
    int mask, cnt;
    int left[10], right[10];

    if (a == 0 || stride <= 0) return 0;
    if (n < 10 * stride) return 0;

    for (mask = 0; mask < 1024; ++mask) {
        int lc = 0, rc = 0;
        int sum_l = 0, sum_r = 0;
        int ordered_l = 1, ordered_r = 1;

        for (cnt = 0; cnt < 10; ++cnt) {
            int v = *(a + cnt * stride);
            if ((mask >> cnt) & 1) {
                if (lc > 0 && left[lc - 1] > v) ordered_l = 0;
                left[lc++] = v;
                sum_l += v;
            } else {
                if (rc > 0 && right[rc - 1] < v) ordered_r = 0;
                right[rc++] = v;
                sum_r += v;
            }
        }

        if (!ordered_l || !ordered_r) continue;

        if (sum_l >= sum_r) {
            if (sum_l - sum_r <= tolerance) return 1;
        } else {
            if (sum_r - sum_l <= tolerance) return 1;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_partition_pattern(const int *a, int n, int stride, int tolerance)
{
    if (a == 0 || stride <= 0) return 0;
    if (n < 10 * stride) return 0;

    int vals[10];
    int idx = 0;
    while (idx < 10) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - idx));
        vint32m1_t v =
            __riscv_vlse32_v_i32m1((const int32_t *)(a + idx * stride), (long)stride * (long)sizeof(int), vl);
        __riscv_vse32_v_i32m1((int32_t *)(vals + idx), v, vl);
        idx += (int)vl;
    }

    int total_sum = 0;
    for (int i = 0; i < 10; ++i) {
        total_sum += vals[i];
    }

    int base_mask = 0;
    while (base_mask < 1024) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(1024 - base_mask));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vm = __riscv_vadd_vx_u32m1(vid, (uint32_t)base_mask, vl);

        vint32m1_t vsum_l = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vlc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vrc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vprev_l = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vprev_r = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t mall = __riscv_vmseq_vv_u32m1_b32(vid, vid, vl);
        vbool32_t mord_l = mall;
        vbool32_t mord_r = mall;

        for (int cnt = 0; cnt < 10; ++cnt) {
            vint32m1_t vv = __riscv_vmv_v_x_i32m1(vals[cnt], vl);

            vuint32m1_t vshift = __riscv_vsrl_vx_u32m1(vm, (unsigned int)cnt, vl);
            vuint32m1_t vbit = __riscv_vand_vx_u32m1(vshift, 1u, vl);
            vbool32_t m_left = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vbool32_t m_right = __riscv_vmnot_m_b32(m_left, vl);

            vbool32_t m_has_l = __riscv_vmsne_vx_i32m1_b32(vlc, 0, vl);
            vbool32_t m_has_r = __riscv_vmsne_vx_i32m1_b32(vrc, 0, vl);

            vbool32_t viol_l = __riscv_vmand_mm_b32(m_left, m_has_l, vl);
            viol_l = __riscv_vmand_mm_b32(viol_l, __riscv_vmsgt_vv_i32m1_b32(vprev_l, vv, vl), vl);
            mord_l = __riscv_vmand_mm_b32(mord_l, __riscv_vmnot_m_b32(viol_l, vl), vl);

            vbool32_t viol_r = __riscv_vmand_mm_b32(m_right, m_has_r, vl);
            viol_r = __riscv_vmand_mm_b32(viol_r, __riscv_vmslt_vv_i32m1_b32(vprev_r, vv, vl), vl);
            mord_r = __riscv_vmand_mm_b32(mord_r, __riscv_vmnot_m_b32(viol_r, vl), vl);

            vprev_l = __riscv_vmerge_vvm_i32m1(vprev_l, vv, m_left, vl);
            vprev_r = __riscv_vmerge_vvm_i32m1(vprev_r, vv, m_right, vl);
            vlc = __riscv_vadd_vx_i32m1_m(m_left, vlc, 1, vl);
            vrc = __riscv_vadd_vx_i32m1_m(m_right, vrc, 1, vl);

            vsum_l = __riscv_vadd_vv_i32m1_m(m_left, vsum_l, vv, vl);
        }

        vbool32_t m_order = __riscv_vmand_mm_b32(mord_l, mord_r, vl);

        vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(total_sum, vl);
        vint32m1_t vsum_r = __riscv_vsub_vv_i32m1(vtotal, vsum_l, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vsum_l, vsum_r, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

        vbool32_t m_tol = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);
        vbool32_t m_good = __riscv_vmand_mm_b32(m_order, m_tol, vl);

        long found = __riscv_vfirst_m_b32(m_good, vl);
        if (found >= 0) return 1;

        base_mask += (int)vl;
    }

    return 0;
}
