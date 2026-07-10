/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0399
 * Dataset record id: teacher::codenet_0823858e641d8e0a_variant_a::grounded_direct_v1
 * sample_id: codenet_0823858e641d8e0a_variant_a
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
int compact_stride_by_bitcount(const unsigned int *src, int count, int stride, int min_bits, unsigned int *dst, int *selected_count)
{
    if (src == 0 || dst == 0 || selected_count == 0 || count <= 0 || stride <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0;
    }

    int i = 0;
    int out = 0;
    int bit_reduction = 0;

    while (i < count) {
        unsigned int v = src[i * stride];
        unsigned int t = v;
        int bits = 0;

        while (t != 0u) {
            t &= (t - 1u);
            ++bits;
        }

        if (bits >= min_bits) {
            dst[out] = v - (unsigned int)bits;
            ++out;
            bit_reduction += bits;
        } else {
            bit_reduction -= bits;
        }

        ++i;
    }

    *selected_count = out;
    return bit_reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_stride_by_bitcount(const unsigned int *src, int count, int stride, int min_bits, unsigned int *dst, int *selected_count)
{
    if (src == 0 || dst == 0 || selected_count == 0 || count <= 0 || stride <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0;
    }

    int out = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);
    size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax32);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const uint32_t *base = (const uint32_t *)(const void *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);

        vuint32m1_t x = v;
        vuint32m1_t m1 = __riscv_vmv_v_x_u32m1(0x55555555u, vl);
        vuint32m1_t m2 = __riscv_vmv_v_x_u32m1(0x33333333u, vl);
        vuint32m1_t m4 = __riscv_vmv_v_x_u32m1(0x0F0F0F0Fu, vl);

        vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
        t = __riscv_vand_vv_u32m1(t, m1, vl);
        x = __riscv_vsub_vv_u32m1(x, t, vl);

        vuint32m1_t a = __riscv_vand_vv_u32m1(x, m2, vl);
        vuint32m1_t b = __riscv_vsrl_vx_u32m1(x, 2, vl);
        b = __riscv_vand_vv_u32m1(b, m2, vl);
        x = __riscv_vadd_vv_u32m1(a, b, vl);

        t = __riscv_vsrl_vx_u32m1(x, 4, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        x = __riscv_vand_vv_u32m1(x, m4, vl);

        t = __riscv_vsrl_vx_u32m1(x, 8, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        t = __riscv_vsrl_vx_u32m1(x, 16, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);

        vuint32m1_t bits = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);

        vbool32_t msel;
        if (min_bits <= 0) {
            msel = __riscv_vmsne_vx_u32m1_b32(bits, 0xFFFFFFFFu, vl);
        } else if (min_bits > 32) {
            msel = __riscv_vmseq_vx_u32m1_b32(bits, 0xFFFFFFFFu, vl);
        } else {
            msel = __riscv_vmsgeu_vx_u32m1_b32(bits, (uint32_t)min_bits, vl);
        }

        vuint32m1_t vsel = __riscv_vsub_vv_u32m1(v, bits, vl);
        vuint32m1_t vcomp = __riscv_vcompress_vm_u32m1(vsel, msel, vl);
        size_t nsel = (size_t)__riscv_vcpop_m_b32(msel, vl);

        if (nsel) {
            size_t vl_store = __riscv_vsetvl_e32m1(nsel);
            __riscv_vse32_v_u32m1(dst + out, vcomp, vl_store);
            out += (int)nsel;
        }

        vint32m1_t vbits = __riscv_vreinterpret_v_u32m1_i32m1(bits);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vbits, vl);
        vint32m1_t vcont = __riscv_vmerge_vvm_i32m1(vneg, vbits, msel, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcont, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax32);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax32);
    int32_t bit_reduction;
    __riscv_vse32_v_i32m1(&bit_reduction, vred, 1);

    *selected_count = out;
    return (int)bit_reduction;
}
