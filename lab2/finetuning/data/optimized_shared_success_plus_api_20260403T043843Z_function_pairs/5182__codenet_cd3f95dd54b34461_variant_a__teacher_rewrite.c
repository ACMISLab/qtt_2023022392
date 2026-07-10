/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5182
 * Dataset record id: teacher::codenet_cd3f95dd54b34461_variant_a::grounded_direct_v1
 * sample_id: codenet_cd3f95dd54b34461_variant_a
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
int decode_octal_stride_update(const int *src, int n, int stride, int bias, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int out = 0;
    int total = 0;

    while (idx < n) {
        int oct = *(src + idx);
        int dec = 0;
        int weight = 1;

        while (oct != 0) {
            int digit = oct % 10;
            if (digit < 0) {
                digit = -digit;
            }
            if (digit >= 8) {
                dec = 0;
                break;
            }
            dec += digit * weight;
            weight *= 8;
            oct /= 10;
        }

        if (dec > 0) {
            if (dec > bias) {
                dst[out] = dec - bias;
            } else {
                dst[out] = dec + bias;
            }
        } else {
            dst[out] = 0;
        }

        total += dst[out];
        out++;
        idx += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_octal_stride_update(const int *src, int n, int stride, int bias, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int count = (n - 1) / stride + 1;
    const ptrdiff_t src_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t voct = __riscv_vlse32_v_i32m1(base, src_byte_stride, vl);

        vint32m1_t vdec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vweight = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m_valid = __riscv_vmseq_vx_i32m1_b32(vdec, 0, vl);

        for (int iter = 0; iter < 10; ++iter) {
            const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(voct, 0, vl);
            const vbool32_t m_act = __riscv_vmand_mm_b32(m_valid, m_nz, vl);
            if (__riscv_vcpop_m_b32(m_act, vl) == 0) {
                break;
            }

            vint32m1_t vdig = __riscv_vrem_vx_i32m1(voct, 10, vl);
            const vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdig, 31, vl);
            vdig = __riscv_vxor_vv_i32m1(vdig, vsign, vl);
            vdig = __riscv_vsub_vv_i32m1(vdig, vsign, vl);

            vbool32_t m_inv = __riscv_vmsge_vx_i32m1_b32(vdig, 8, vl);
            m_inv = __riscv_vmand_mm_b32(m_act, m_inv, vl);
            const vbool32_t m_ok =
                __riscv_vmand_mm_b32(m_act, __riscv_vmnot_m_b32(m_inv, vl), vl);

            const vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vweight, vl);
            vdec = __riscv_vadd_vv_i32m1_m(m_ok, vdec, vprod, vl);

            m_valid = __riscv_vmand_mm_b32(m_valid, __riscv_vmnot_m_b32(m_inv, vl), vl);
            vweight = __riscv_vmul_vx_i32m1(vweight, 8, vl);
            voct = __riscv_vdiv_vx_i32m1(voct, 10, vl);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vdec = __riscv_vmerge_vvm_i32m1(vzero, vdec, m_valid, vl);

        const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdec, 0, vl);
        const vint32m1_t vbias = __riscv_vmv_v_x_i32m1(bias, vl);
        const vint32m1_t vplus = __riscv_vadd_vv_i32m1(vdec, vbias, vl);
        const vint32m1_t vminus = __riscv_vsub_vv_i32m1(vdec, vbias, vl);
        const vbool32_t m_gtbias = __riscv_vmsgt_vx_i32m1_b32(vdec, bias, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vplus, vminus, m_gtbias, vl);
        vout = __riscv_vmerge_vvm_i32m1(vzero, vout, m_pos, vl);

        __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
}
