/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0549
 * Dataset record id: teacher::codenet_1285ab5ab3efd16a_variant_a::grounded_direct_v1
 * sample_id: codenet_1285ab5ab3efd16a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int stride_factor_fold(const int *src, int *dst, int count, int stride, int max_divisor) {
    if (count <= 0 || stride <= 0 || max_divisor < 2) {
        return 0;
    }

    int i = 0;
    int total = 0;
    while (i < count) {
        int value = *(src + i * stride);
        int sign = 1;
        if (value < 0) {
            sign = -1;
            value = -value;
        }

        int d = 2;
        int peel_score = 0;
        while (d <= max_divisor && value > 1) {
            if (value % d == 0) {
                value /= d;
                peel_score += d;
                if ((peel_score & 1) == 0) {
                    d += 1;
                }
            } else {
                d += (d == 2) ? 1 : 2;
            }
        }

        int result = sign * value;
        if (peel_score > max_divisor) {
            result -= peel_score / 2;
        } else if (peel_score == 0) {
            result += i;
        } else {
            result += peel_score;
        }

        *(dst + i) = result;
        total += result;
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_factor_fold(const int *src, int *dst, int count, int stride, int max_divisor)
{
    if (count <= 0 || stride <= 0 || max_divisor < 2) {
        return 0;
    }

    int total = 0;
    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl1 = __riscv_vsetvl_e32m1(1);

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * stride, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vsign = __riscv_vmerge_vvm_i32m1(vone, vneg1, mneg, vl);

        vint32m1_t vshift = __riscv_vsra_vx_i32m1(vx, 31, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vx, vshift, vl), vshift, vl);

        vint32m1_t vd = __riscv_vmv_v_x_i32m1(2, vl);
        vint32m1_t vpeel = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m_val_gt1 = __riscv_vmsgt_vx_i32m1_b32(vabs, 1, vl);
        vbool32_t m_d_le = __riscv_vmsle_vx_i32m1_b32(vd, max_divisor, vl);
        vbool32_t active = __riscv_vmand_mm_b32(m_val_gt1, m_d_le, vl);

        while (__riscv_vcpop_m_b32(active, vl) != 0) {
            vint32m1_t vrem = __riscv_vrem_vv_i32m1(vabs, vd, vl);
            vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_div = __riscv_vmand_mm_b32(active, m_rem0, vl);
            vbool32_t m_notdiv = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl), vl);

            vint32m1_t vdivv = __riscv_vdiv_vv_i32m1(vabs, vd, vl);
            vabs = __riscv_vmerge_vvm_i32m1(vabs, vdivv, m_div, vl);

            vint32m1_t vpeel_add = __riscv_vadd_vv_i32m1(vpeel, vd, vl);
            vpeel = __riscv_vmerge_vvm_i32m1(vpeel, vpeel_add, m_div, vl);

            vint32m1_t vpeel_lsb = __riscv_vand_vx_i32m1(vpeel, 1, vl);
            vbool32_t m_peel_even = __riscv_vmseq_vx_i32m1_b32(vpeel_lsb, 0, vl);
            vbool32_t m_inc1 = __riscv_vmand_mm_b32(m_div, m_peel_even, vl);
            vint32m1_t vd_inc1 = __riscv_vadd_vx_i32m1(vd, 1, vl);
            vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc1, m_inc1, vl);

            vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(vd, 2, vl);
            vint32m1_t vstep = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(2, vl), __riscv_vmv_v_x_i32m1(1, vl), m_is2, vl);
            vint32m1_t vd_add = __riscv_vadd_vv_i32m1(vd, vstep, vl);
            vd = __riscv_vmerge_vvm_i32m1(vd, vd_add, m_notdiv, vl);

            m_val_gt1 = __riscv_vmsgt_vx_i32m1_b32(vabs, 1, vl);
            m_d_le = __riscv_vmsle_vx_i32m1_b32(vd, max_divisor, vl);
            active = __riscv_vmand_mm_b32(m_val_gt1, m_d_le, vl);
        }

        vint32m1_t vres = __riscv_vmul_vv_i32m1(vsign, vabs, vl);

        vbool32_t m_peel_gt = __riscv_vmsgt_vx_i32m1_b32(vpeel, max_divisor, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vpeel, 1, vl);
        vint32m1_t vres_sub = __riscv_vsub_vv_i32m1(vres, vhalf, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, vres_sub, m_peel_gt, vl);

        vbool32_t m_peel_eq0 = __riscv_vmseq_vx_i32m1_b32(vpeel, 0, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vint32m1_t vindex = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vint32m1_t vres_add_i = __riscv_vadd_vv_i32m1(vres, vindex, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, vres_add_i, m_peel_eq0, vl);

        vbool32_t m_peel_ne0 = __riscv_vmsne_vx_i32m1_b32(vpeel, 0, vl);
        vbool32_t m_peel_le = __riscv_vmsle_vx_i32m1_b32(vpeel, max_divisor, vl);
        vbool32_t m_add_peel = __riscv_vmand_mm_b32(m_peel_ne0, m_peel_le, vl);
        vint32m1_t vres_add_peel = __riscv_vadd_vv_i32m1(vres, vpeel, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, vres_add_peel, m_add_peel, vl);

        __riscv_vse32_v_i32m1(dst + i, vres, vl);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vres, vacc, vl);
        int partial[1];
        __riscv_vse32_v_i32m1(partial, vred, vl1);
        total += partial[0];

        i += (int)vl;
    }

    return total;
}
