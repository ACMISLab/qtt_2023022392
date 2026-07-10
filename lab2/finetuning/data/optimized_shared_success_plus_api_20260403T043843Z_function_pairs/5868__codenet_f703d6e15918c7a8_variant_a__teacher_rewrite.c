/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5868
 * Dataset record id: teacher::codenet_f703d6e15918c7a8_variant_a::grounded_direct_v1
 * sample_id: codenet_f703d6e15918c7a8_variant_a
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
int stride_digit_reduce(const int *src, int n, int stride, int gate, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) return 0;

    int idx = 0;
    int acc = 0;
    while (idx < n) {
        long long x = src[idx];
        if (x < 0) x = -x;

        int digits = 1;
        if (x != 0) {
            digits = 0;
            while (x > 0) {
                digits++;
                x /= 10;
            }
        }

        int prev = (idx >= stride) ? src[idx - stride] : src[idx];
        int diff = src[idx] - prev;

        if (digits >= gate && diff > 0) {
            dst[idx] = diff + digits;
            acc += dst[idx];
        } else {
            dst[idx] = diff - digits;
            acc += dst[idx];
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_reduce(const int *src, int n, int stride, int gate, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long tmp = (long long)n + (long long)stride - 1LL;
    int count = (int)(tmp / (long long)stride);
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int prev_last = src[0];

    int i = 0;
    for (; i + (int)vlmax <= count; i += (int)vlmax) {
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        const vint32m1_t vval = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);

        const vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vval, prev_last, vlmax);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vval, vprev, vlmax);

        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vval, 0, vlmax);
        const vint32m1_t vneg = __riscv_vneg_v_i32m1(vval, vlmax);
        const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vval, vneg, mneg, vlmax);
        const vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vint32m1_t vdigits = vone;
        vbool32_t m;
        vint32m1_t vinc;

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);

        vint32m1_t vout = __riscv_vsub_vv_i32m1(vdiff, vdigits, vlmax);

        const vbool32_t mdigits = __riscv_vmsge_vx_i32m1_b32(vdigits, gate, vlmax);
        const vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vlmax);
        const vbool32_t msel = __riscv_vmand_mm_b32(mdigits, mpos, vlmax);

        const vint32m1_t vtwod = __riscv_vadd_vv_i32m1(vdigits, vdigits, vlmax);
        const vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vzero, vtwod, msel, vlmax);
        vout = __riscv_vadd_vv_i32m1(vout, vadj, vlmax);

        __riscv_vsse32_v_i32m1((int32_t *)(dst + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride,
                              vout, vlmax);

        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vlmax);

        prev_last = src[((ptrdiff_t)i + (ptrdiff_t)vlmax - 1) * (ptrdiff_t)stride];
    }

    if (i < count) {
        const int remaining = count - i;
        const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        const vint32m1_t vval = __riscv_vlse32_v_i32m1_m(mvalid, base, byte_stride, vlmax);

        const vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vval, prev_last, vlmax);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vval, vprev, vlmax);

        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vval, 0, vlmax);
        const vint32m1_t vneg = __riscv_vneg_v_i32m1(vval, vlmax);
        const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vval, vneg, mneg, vlmax);
        const vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vint32m1_t vdigits = vone;
        vbool32_t m;
        vint32m1_t vinc;

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);
        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vlmax);
        vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, vinc, vlmax);

        vint32m1_t vout = __riscv_vsub_vv_i32m1(vdiff, vdigits, vlmax);

        const vbool32_t mdigits = __riscv_vmsge_vx_i32m1_b32(vdigits, gate, vlmax);
        const vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vlmax);
        const vbool32_t msel = __riscv_vmand_mm_b32(mdigits, mpos, vlmax);

        const vint32m1_t vtwod = __riscv_vadd_vv_i32m1(vdigits, vdigits, vlmax);
        const vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vzero, vtwod, msel, vlmax);
        vout = __riscv_vadd_vv_i32m1(vout, vadj, vlmax);

        __riscv_vsse32_v_i32m1_m(mvalid, (int32_t *)(dst + (ptrdiff_t)i * (ptrdiff_t)stride),
                                byte_stride, vout, vlmax);
        const vint32m1_t vout_valid = __riscv_vmerge_vvm_i32m1(vzero, vout, mvalid, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout_valid, vlmax);
    }

    const vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t acc;
    __riscv_vse32_v_i32m1(&acc, vres, 1);
    return (int)acc;
}
