/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4880
 * Dataset record id: teacher::codenet_befe16a59d7e5dd6_variant_a::grounded_direct_v1
 * sample_id: codenet_befe16a59d7e5dd6_variant_a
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
long long expand_series_with_conditions(const int *input, int len, int in_stride, int *output, int *out_len) {
    if (out_len) {
        *out_len = 0;
    }
    if (input == 0 || output == 0 || out_len == 0 || len <= 0 || in_stride <= 0) {
        return 0;
    }

    int op = 0;
    long long transition_cost = 0;

    for (int i = 0; i < len - 1; ++i) {
        int a = input[i * in_stride];
        int b = input[(i + 1) * in_stride];
        int delta = b - a;
        int abs_delta = delta >= 0 ? delta : -delta;

        output[op++] = a;
        transition_cost += abs_delta;

        if ((a <= 0 && b > 0) ||
            (a >= 0 && b < 0) ||
            abs_delta > 24 ||
            (((i & 1) == 0) && b < a)) {
            int bridge = a + delta / 2;
            output[op++] = bridge;
            transition_cost += (bridge >= 0 ? bridge : -bridge) / 8;
        }
    }

    output[op++] = input[(len - 1) * in_stride];
    *out_len = op;
    return transition_cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long expand_series_with_conditions(const int *input, int len, int in_stride, int *output, int *out_len)
{
    if (out_len) {
        *out_len = 0;
    }
    if (input == 0 || output == 0 || out_len == 0 || len <= 0 || in_stride <= 0) {
        return 0;
    }

    int op = 0;
    int n_pairs = len - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)in_stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int vlmax_i = (int)vlmax;

    size_t vl_reduce = 0;
    long long scalar_cost = 0;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, 1);

    int i = 0;
    if (n_pairs > 0 && vlmax_i > 0) {
        int vec_end = n_pairs - (n_pairs % vlmax_i);
        if (vec_end > 0) {
            size_t vl = vlmax;
            vl_reduce = vlmax;
            vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (i = 0; i < vec_end; i += vlmax_i) {
                vint32m1_t va =
                    __riscv_vlse32_v_i32m1(input + (ptrdiff_t)i * (ptrdiff_t)in_stride, byte_stride, vl);
                vint32m1_t vb =
                    __riscv_vlse32_v_i32m1(input + ((ptrdiff_t)i + 1) * (ptrdiff_t)in_stride, byte_stride, vl);

                vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vb, va, vl);
                vbool32_t d_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
                vint32m1_t vdelta_neg = __riscv_vneg_v_i32m1(vdelta, vl);
                vint32m1_t vabs_delta = __riscv_vmerge_vvm_i32m1(vdelta, vdelta_neg, d_neg, vl);

                vbool32_t a_le0 = __riscv_vmsle_vx_i32m1_b32(va, 0, vl);
                vbool32_t a_ge0 = __riscv_vmsge_vx_i32m1_b32(va, 0, vl);
                vbool32_t b_gt0 = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vl);
                vbool32_t b_lt0 = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);

                vbool32_t sign_pos = __riscv_vmand_mm_b32(a_le0, b_gt0, vl);
                vbool32_t sign_neg = __riscv_vmand_mm_b32(a_ge0, b_lt0, vl);
                vbool32_t large_step = __riscv_vmsgt_vx_i32m1_b32(vabs_delta, 24, vl);

                vbool32_t b_lt_a = __riscv_vmslt_vv_i32m1_b32(vb, va, vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1, vl);
                vbool32_t even = __riscv_vmseq_vx_u32m1_b32(vpar, 0, vl);
                vbool32_t even_decrease = __riscv_vmand_mm_b32(even, b_lt_a, vl);

                vbool32_t bridge_m = __riscv_vmor_mm_b32(sign_pos, sign_neg, vl);
                bridge_m = __riscv_vmor_mm_b32(bridge_m, large_step, vl);
                bridge_m = __riscv_vmor_mm_b32(bridge_m, even_decrease, vl);

                vuint32m1_t vpref = __riscv_viota_m_u32m1(bridge_m, vl);
                vuint32m1_t vpos = __riscv_vadd_vv_u32m1(vid, vpref, vl);
                vpos = __riscv_vadd_vx_u32m1(vpos, (uint32_t)op, vl);

                vuint32m1_t voffs = __riscv_vsll_vx_u32m1(vpos, 2, vl);
                __riscv_vsuxei32_v_i32m1((int32_t *)output, voffs, va, vl);

                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdelta, 1, vl);
                vint32m1_t d_lsb = __riscv_vand_vx_i32m1(vdelta, 1, vl);
                vbool32_t d_odd = __riscv_vmsne_vx_i32m1_b32(d_lsb, 0, vl);
                vbool32_t d_negodd = __riscv_vmand_mm_b32(d_neg, d_odd, vl);
                vint32m1_t d_corr =
                    __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, d_negodd, vl);
                vint32m1_t vdelta2 = __riscv_vadd_vv_i32m1(vhalf, d_corr, vl);
                vint32m1_t vbridge = __riscv_vadd_vv_i32m1(va, vdelta2, vl);

                vuint32m1_t vpos_b = __riscv_vadd_vx_u32m1(vpos, 1, vl);
                vuint32m1_t voffs_b = __riscv_vsll_vx_u32m1(vpos_b, 2, vl);
                __riscv_vsuxei32_v_i32m1_m(bridge_m, (int32_t *)output, voffs_b, vbridge, vl);

                vbool32_t b_neg = __riscv_vmslt_vx_i32m1_b32(vbridge, 0, vl);
                vint32m1_t vbridge_neg = __riscv_vneg_v_i32m1(vbridge, vl);
                vint32m1_t vabs_bridge = __riscv_vmerge_vvm_i32m1(vbridge, vbridge_neg, b_neg, vl);

                vint32m1_t vbridge_cost = __riscv_vsra_vx_i32m1(vabs_bridge, 3, vl);
                vint32m1_t vbridge_cost_m = __riscv_vmerge_vvm_i32m1(
                    __riscv_vmv_v_x_i32m1(0, vl), vbridge_cost, bridge_m, vl);
                vint32m1_t vcost = __riscv_vadd_vv_i32m1(vabs_delta, vbridge_cost_m, vl);
                vacc = __riscv_vwmacc_vx_i64m2(vacc, 1, vcost, vl);

                op += vlmax_i + (int)__riscv_vcpop_m_b32(bridge_m, vl);
            }
        } else {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n_pairs);
            vl_reduce = vl;
            vacc = __riscv_vmv_v_x_i64m2(0, vl);

            vint32m1_t va =
                __riscv_vlse32_v_i32m1(input + (ptrdiff_t)0 * (ptrdiff_t)in_stride, byte_stride, vl);
            vint32m1_t vb =
                __riscv_vlse32_v_i32m1(input + ((ptrdiff_t)0 + 1) * (ptrdiff_t)in_stride, byte_stride, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vb, va, vl);
            vbool32_t d_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
            vint32m1_t vdelta_neg = __riscv_vneg_v_i32m1(vdelta, vl);
            vint32m1_t vabs_delta = __riscv_vmerge_vvm_i32m1(vdelta, vdelta_neg, d_neg, vl);

            vbool32_t a_le0 = __riscv_vmsle_vx_i32m1_b32(va, 0, vl);
            vbool32_t a_ge0 = __riscv_vmsge_vx_i32m1_b32(va, 0, vl);
            vbool32_t b_gt0 = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vl);
            vbool32_t b_lt0 = __riscv_vmslt_vx_i32m1_b32(vb, 0, vl);

            vbool32_t sign_pos = __riscv_vmand_mm_b32(a_le0, b_gt0, vl);
            vbool32_t sign_neg = __riscv_vmand_mm_b32(a_ge0, b_lt0, vl);
            vbool32_t large_step = __riscv_vmsgt_vx_i32m1_b32(vabs_delta, 24, vl);

            vbool32_t b_lt_a = __riscv_vmslt_vv_i32m1_b32(vb, va, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)0, vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1, vl);
            vbool32_t even = __riscv_vmseq_vx_u32m1_b32(vpar, 0, vl);
            vbool32_t even_decrease = __riscv_vmand_mm_b32(even, b_lt_a, vl);

            vbool32_t bridge_m = __riscv_vmor_mm_b32(sign_pos, sign_neg, vl);
            bridge_m = __riscv_vmor_mm_b32(bridge_m, large_step, vl);
            bridge_m = __riscv_vmor_mm_b32(bridge_m, even_decrease, vl);

            vuint32m1_t vpref = __riscv_viota_m_u32m1(bridge_m, vl);
            vuint32m1_t vpos = __riscv_vadd_vv_u32m1(vid, vpref, vl);
            vpos = __riscv_vadd_vx_u32m1(vpos, (uint32_t)op, vl);

            vuint32m1_t voffs = __riscv_vsll_vx_u32m1(vpos, 2, vl);
            __riscv_vsuxei32_v_i32m1((int32_t *)output, voffs, va, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdelta, 1, vl);
            vint32m1_t d_lsb = __riscv_vand_vx_i32m1(vdelta, 1, vl);
            vbool32_t d_odd = __riscv_vmsne_vx_i32m1_b32(d_lsb, 0, vl);
            vbool32_t d_negodd = __riscv_vmand_mm_b32(d_neg, d_odd, vl);
            vint32m1_t d_corr =
                __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, d_negodd, vl);
            vint32m1_t vdelta2 = __riscv_vadd_vv_i32m1(vhalf, d_corr, vl);
            vint32m1_t vbridge = __riscv_vadd_vv_i32m1(va, vdelta2, vl);

            vuint32m1_t vpos_b = __riscv_vadd_vx_u32m1(vpos, 1, vl);
            vuint32m1_t voffs_b = __riscv_vsll_vx_u32m1(vpos_b, 2, vl);
            __riscv_vsuxei32_v_i32m1_m(bridge_m, (int32_t *)output, voffs_b, vbridge, vl);

            vbool32_t b_neg = __riscv_vmslt_vx_i32m1_b32(vbridge, 0, vl);
            vint32m1_t vbridge_neg = __riscv_vneg_v_i32m1(vbridge, vl);
            vint32m1_t vabs_bridge = __riscv_vmerge_vvm_i32m1(vbridge, vbridge_neg, b_neg, vl);

            vint32m1_t vbridge_cost = __riscv_vsra_vx_i32m1(vabs_bridge, 3, vl);
            vint32m1_t vbridge_cost_m = __riscv_vmerge_vvm_i32m1(
                __riscv_vmv_v_x_i32m1(0, vl), vbridge_cost, bridge_m, vl);
            vint32m1_t vcost = __riscv_vadd_vv_i32m1(vabs_delta, vbridge_cost_m, vl);
            vacc = __riscv_vwmacc_vx_i64m2(vacc, 1, vcost, vl);

            op += (int)vl + (int)__riscv_vcpop_m_b32(bridge_m, vl);
            i = n_pairs;
        }
    }

    for (; i < n_pairs; ++i) {
        int a = input[(ptrdiff_t)i * (ptrdiff_t)in_stride];
        int b = input[(ptrdiff_t)(i + 1) * (ptrdiff_t)in_stride];
        int delta = b - a;
        int abs_delta = delta >= 0 ? delta : -delta;

        output[op++] = a;
        scalar_cost += (long long)abs_delta;

        if ((a <= 0 && b > 0) ||
            (a >= 0 && b < 0) ||
            abs_delta > 24 ||
            (((i & 1) == 0) && b < a)) {
            int bridge = a + delta / 2;
            output[op++] = bridge;
            scalar_cost += (long long)((bridge >= 0 ? bridge : -bridge) / 8);
        }
    }

    output[op++] = input[(ptrdiff_t)(len - 1) * (ptrdiff_t)in_stride];
    *out_len = op;

    long long vec_cost = 0;
    if (vl_reduce != 0) {
        vint64m1_t vreduced =
            __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vl_reduce);
        vec_cost = (long long)__riscv_vmv_x_s_i64m1_i64(vreduced);
    }
    return vec_cost + scalar_cost;
}
