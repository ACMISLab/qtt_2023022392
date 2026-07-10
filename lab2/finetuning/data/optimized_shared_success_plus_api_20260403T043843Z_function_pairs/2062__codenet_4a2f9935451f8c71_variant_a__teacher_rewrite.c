/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2062
 * Dataset record id: teacher::codenet_4a2f9935451f8c71_variant_a::grounded_direct_v1
 * sample_id: codenet_4a2f9935451f8c71_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int stride_decimal_filter_reduce(const int *src, int n, int step, int threshold, int *flags) {
    if (!src || !flags || n <= 0 || step <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        flags[i] = 0;
        i++;
    }

    int checksum = 0;
    i = 0;
    while (i < n) {
        int v = *(src + i);
        unsigned int mag = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

        int digit_stack[16];
        int sp = 0;

        if (mag == 0u) {
            digit_stack[sp++] = 0;
        } else {
            while (mag != 0u && sp < 16) {
                digit_stack[sp++] = (int)(mag % 10u);
                mag /= 10u;
            }
        }

        int digit_sum = 0;
        int weighted = 0;
        int pos = 1;
        while (sp > 0) {
            int d = digit_stack[--sp];
            digit_sum += d;
            weighted += d * pos;
            pos++;
        }

        if (v > threshold) {
            flags[i] = 1;
            checksum += digit_sum;
        } else if (v == threshold && (weighted % 3 == 0)) {
            flags[i] = 1;
            checksum += weighted;
        } else {
            flags[i] = -1;
            checksum -= digit_sum;
        }

        i += step;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_decimal_filter_reduce(const int *src, int n, int step, int threshold, int *flags)
{
    if (!src || !flags || n <= 0 || step <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flags + i, vz, vl);
        i += (int)vl;
    }

    const int count = (n - 1) / step + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        int base_idx = k * step;

        const vint32m1_t vv = __riscv_vlse32_v_i32m1(src + base_idx, byte_stride, vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        const vint32m1_t v_plus1 = __riscv_vadd_vx_i32m1(vv, 1, vl);
        const vint32m1_t v_neg_plus1 = __riscv_vneg_v_i32m1(v_plus1, vl);
        const vint32m1_t v_abs = __riscv_vadd_vx_i32m1(v_neg_plus1, 1, vl);
        const vint32m1_t v_mag_i = __riscv_vmerge_vvm_i32m1(vv, v_abs, m_neg, vl);
        vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(v_mag_i);

        const vbool32_t m_mag0 = __riscv_vmseq_vx_u32m1_b32(vmag, 0u, vl);

        vint32m1_t vsum = vzero32;
        vint32m1_t vrev = vzero32;
        vint32m1_t vcnt = vzero32;

        for (int pos = 1; pos <= 16; ++pos) {
            const vbool32_t m_active = __riscv_vmsne_vx_u32m1_b32(vmag, 0u, vl);

            const vuint32m1_t vdig_u = __riscv_vremu_vx_u32m1(vmag, 10u, vl);
            vmag = __riscv_vdivu_vx_u32m1(vmag, 10u, vl);

            const vint32m1_t vdig = __riscv_vreinterpret_v_u32m1_i32m1(vdig_u);
            const vint32m1_t vdig_act = __riscv_vmerge_vvm_i32m1(vzero32, vdig, m_active, vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, vdig_act, vl);
            vrev = __riscv_vadd_vv_i32m1(vrev, __riscv_vmul_vx_i32m1(vdig_act, pos, vl), vl);

            const vint32m1_t vcnt_add = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_active, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vcnt_add, vl);
        }

        vcnt = __riscv_vmerge_vxm_i32m1(vcnt, 1, m_mag0, vl);

        const vint32m1_t vcnt1 = __riscv_vadd_vx_i32m1(vcnt, 1, vl);
        const vint32m1_t vmul = __riscv_vmul_vv_i32m1(vcnt1, vsum, vl);
        const vint32m1_t vweighted = __riscv_vsub_vv_i32m1(vmul, vrev, vl);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
        const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vv, threshold, vl);
        const vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vweighted, 3, vl);
        const vbool32_t m_mod0 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);
        const vbool32_t m_eq_mod = __riscv_vmand_mm_b32(m_eq, m_mod0, vl);
        const vbool32_t m_set = __riscv_vmor_mm_b32(m_gt, m_eq_mod, vl);

        vint32m1_t vflag = __riscv_vmv_v_x_i32m1(-1, vl);
        vflag = __riscv_vmerge_vxm_i32m1(vflag, 1, m_set, vl);
        __riscv_vsse32_v_i32m1(flags + base_idx, byte_stride, vflag, vl);

        vint32m1_t vcontrib = __riscv_vsub_vv_i32m1(vzero32, vsum, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vsum, m_gt, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vweighted, m_eq_mod, vl);

        const vint64m2_t vcontrib64 = __riscv_vwadd_vx_i64m2(vcontrib, 0, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vcontrib64, vl);

        k += (int)vl;
    }

    int checksum = 0;
    {
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vlmax);
        int64_t part = 0;
        __riscv_vse64_v_i64m1(&part, vred, 1);
        checksum = (int)part;
    }

    return checksum;
}
