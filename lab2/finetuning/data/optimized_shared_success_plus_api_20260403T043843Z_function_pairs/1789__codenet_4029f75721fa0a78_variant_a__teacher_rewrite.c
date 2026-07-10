/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1789
 * Dataset record id: teacher::codenet_4029f75721fa0a78_variant_a::grounded_direct_v1
 * sample_id: codenet_4029f75721fa0a78_variant_a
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
int reduce_composite_stride_sum(const int *values, int n, int stride, unsigned char *prime_flag, int *lane_sum) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        prime_flag[i] = 1;
    }
    if (n > 0) prime_flag[0] = 0;
    if (n > 1) prime_flag[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (prime_flag[i]) {
            for (int j = i + i; j < n; j += i) {
                prime_flag[j] = 0;
            }
        }
    }

    lane_sum[0] = 0;
    lane_sum[1] = 0;
    lane_sum[2] = 0;
    lane_sum[3] = 0;

    int total = 0;
    for (int idx = 2; idx < n; idx += stride) {
        int lane = idx & 3;
        int x = values[idx];

        if (!prime_flag[idx]) {
            if (idx >= 3 && !prime_flag[idx - 1]) {
                x += values[idx - 1];
            }
            lane_sum[lane] += x;
            total += x;
        } else if (x < 0) {
            lane_sum[lane] -= x;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_composite_stride_sum(const int *values, int n, int stride, unsigned char *prime_flag, int *lane_sum)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        prime_flag[i] = 1;
    }
    if (n > 0) {
        prime_flag[0] = 0;
    }
    if (n > 1) {
        prime_flag[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (prime_flag[i]) {
            for (int j = i + i; j < n; j += i) {
                prime_flag[j] = 0;
            }
        }
    }

    lane_sum[0] = 0;
    lane_sum[1] = 0;
    lane_sum[2] = 0;
    lane_sum[3] = 0;

    int count = 0;
    if (n > 2) {
        count = (n - 3) / stride + 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    if (count <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vseq = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vseq_stride = __riscv_vmul_vx_u32m1(vseq, (uint32_t)stride, vlmax);

    vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint8mf4_t vone_u8 = __riscv_vmv_v_x_u8mf4((uint8_t)1, vlmax);

    vint32m1_t vtotal_acc = vzero_i;
    vint32m1_t vlane0_acc = vzero_i;
    vint32m1_t vlane1_acc = vzero_i;
    vint32m1_t vlane2_acc = vzero_i;
    vint32m1_t vlane3_acc = vzero_i;

    for (int pos = 0; pos < count; pos += (int)vlmax) {
        int rem = count - pos;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vseq, (uint32_t)rem, vlmax);

        int base_idx = 2 + pos * stride;
        const int *base_val = values + base_idx;
        const unsigned char *base_pf = prime_flag + base_idx;

        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m_active, base_val, byte_stride, vlmax);
        vx = __riscv_vmerge_vvm_i32m1(vzero_i, vx, m_active, vlmax);

        vint32m1_t vprev = __riscv_vlse32_v_i32m1_m(m_active, base_val - 1, byte_stride, vlmax);
        vprev = __riscv_vmerge_vvm_i32m1(vzero_i, vprev, m_active, vlmax);

        vuint8mf4_t vpf = __riscv_vlse8_v_u8mf4_m(m_active, base_pf, (ptrdiff_t)stride, vlmax);
        vuint8mf4_t vpf_prev =
            __riscv_vlse8_v_u8mf4_m(m_active, base_pf - 1, (ptrdiff_t)stride, vlmax);
        vpf = __riscv_vmerge_vvm_u8mf4(vone_u8, vpf, m_active, vlmax);
        vpf_prev = __riscv_vmerge_vvm_u8mf4(vone_u8, vpf_prev, m_active, vlmax);

        vbool32_t m_composite = __riscv_vmseq_vx_u8mf4_b32(vpf, 0, vlmax);
        m_composite = __riscv_vmand_mm_b32(m_active, m_composite, vlmax);

        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vseq_stride, (uint32_t)base_idx, vlmax);
        vuint32m1_t vlane = __riscv_vand_vx_u32m1(vidx, 3u, vlmax);

        vbool32_t m_prev_valid = __riscv_vmsgtu_vx_u32m1_b32(vidx, 2u, vlmax);
        vbool32_t m_prev_comp = __riscv_vmseq_vx_u8mf4_b32(vpf_prev, 0, vlmax);
        vbool32_t m_add_prev = __riscv_vmand_mm_b32(m_composite, m_prev_valid, vlmax);
        m_add_prev = __riscv_vmand_mm_b32(m_add_prev, m_prev_comp, vlmax);

        vint32m1_t vx_plus_prev = __riscv_vadd_vv_i32m1(vx, vprev, vlmax);
        vint32m1_t vx_total = __riscv_vmerge_vvm_i32m1(vx, vx_plus_prev, m_add_prev, vlmax);

        vint32m1_t vcomp_add = __riscv_vmerge_vvm_i32m1(vzero_i, vx_total, m_composite, vlmax);
        vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vcomp_add, vlmax);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        vbool32_t m_prime = __riscv_vmnot_m_b32(m_composite, vlmax);
        vbool32_t m_prime_neg = __riscv_vmand_mm_b32(m_prime, m_neg, vlmax);
        vint32m1_t vnegx = __riscv_vneg_v_i32m1(vx, vlmax);

        vint32m1_t vcontrib = vcomp_add;
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vnegx, m_prime_neg, vlmax);

        vbool32_t m_lane0 = __riscv_vmseq_vx_u32m1_b32(vlane, 0u, vlmax);
        vbool32_t m_lane1 = __riscv_vmseq_vx_u32m1_b32(vlane, 1u, vlmax);
        vbool32_t m_lane2 = __riscv_vmseq_vx_u32m1_b32(vlane, 2u, vlmax);
        vbool32_t m_lane3 = __riscv_vmseq_vx_u32m1_b32(vlane, 3u, vlmax);

        vlane0_acc = __riscv_vadd_vv_i32m1(vlane0_acc,
                                           __riscv_vmerge_vvm_i32m1(vzero_i, vcontrib, m_lane0, vlmax),
                                           vlmax);
        vlane1_acc = __riscv_vadd_vv_i32m1(vlane1_acc,
                                           __riscv_vmerge_vvm_i32m1(vzero_i, vcontrib, m_lane1, vlmax),
                                           vlmax);
        vlane2_acc = __riscv_vadd_vv_i32m1(vlane2_acc,
                                           __riscv_vmerge_vvm_i32m1(vzero_i, vcontrib, m_lane2, vlmax),
                                           vlmax);
        vlane3_acc = __riscv_vadd_vv_i32m1(vlane3_acc,
                                           __riscv_vmerge_vvm_i32m1(vzero_i, vcontrib, m_lane3, vlmax),
                                           vlmax);
    }

    vint32m1_t vred_init = vzero_i;
    int total = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vtotal_acc, vred_init, vlmax));

    lane_sum[0] =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vlane0_acc, vred_init, vlmax));
    lane_sum[1] =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vlane1_acc, vred_init, vlmax));
    lane_sum[2] =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vlane2_acc, vred_init, vlmax));
    lane_sum[3] =
        __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vlane3_acc, vred_init, vlmax));

    return total;
}
