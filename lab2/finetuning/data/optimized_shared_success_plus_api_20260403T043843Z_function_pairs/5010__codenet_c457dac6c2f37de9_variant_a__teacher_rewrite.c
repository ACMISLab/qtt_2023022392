/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5010
 * Dataset record id: teacher::codenet_c457dac6c2f37de9_variant_a::grounded_direct_v1
 * sample_id: codenet_c457dac6c2f37de9_variant_a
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
int stride_conditional_reduce(const int *input, int *output, int length, int stride, int trigger_bits)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int total = 0;
    const int *ptr = input;

    while (i < length) {
        int value = *ptr;
        unsigned int temp = (unsigned int)value;
        int bit_count = 0;

        while (temp != 0u) {
            bit_count += (int)(temp & 1u);
            temp >>= 1;
        }

        int adjusted;
        if (bit_count >= trigger_bits) {
            adjusted = value - bit_count;
        } else if ((i & 1) == 0) {
            adjusted = value + (trigger_bits - bit_count);
        } else {
            adjusted = value - (trigger_bits - bit_count);
        }

        output[i] = adjusted;

        if ((adjusted & 1) == 0) {
            total += adjusted;
        } else {
            total -= adjusted;
        }

        ptr += stride;
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *input, int *output, int length, int stride, int trigger_bits)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax_used = 0;
    vint32m1_t vacc;

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        vint32m1_t vval = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(vval);

        vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
        t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
        x = __riscv_vsub_vv_u32m1(x, t, vl);

        vuint32m1_t a = __riscv_vand_vx_u32m1(x, 0x33333333u, vl);
        vuint32m1_t b = __riscv_vsrl_vx_u32m1(x, 2, vl);
        b = __riscv_vand_vx_u32m1(b, 0x33333333u, vl);
        x = __riscv_vadd_vv_u32m1(a, b, vl);

        x = __riscv_vadd_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 4, vl), vl);
        x = __riscv_vand_vx_u32m1(x, 0x0f0f0f0fu, vl);
        x = __riscv_vadd_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 8, vl), vl);
        x = __riscv_vadd_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 16, vl), vl);
        x = __riscv_vand_vx_u32m1(x, 0x3fu, vl);

        vint32m1_t vcount = __riscv_vreinterpret_v_u32m1_i32m1(x);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vcount, trigger_bits, vl);

        vint32m1_t vadj_ge = __riscv_vsub_vv_i32m1(vval, vcount, vl);

        vint32m1_t vtb = __riscv_vmv_v_x_i32m1(trigger_bits, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vtb, vcount, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

        vint32m1_t vplus = __riscv_vadd_vv_i32m1(vval, vdiff, vl);
        vint32m1_t vminus = __riscv_vsub_vv_i32m1(vval, vdiff, vl);
        vint32m1_t vadj_lt = __riscv_vmerge_vvm_i32m1(vminus, vplus, m_even, vl);

        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vadj_lt, vadj_ge, m_ge, vl);
        __riscv_vse32_v_i32m1(output + i, vadj, vl);

        vint32m1_t vbit = __riscv_vand_vx_i32m1(vadj, 1, vl);
        vbool32_t m_adj_even = __riscv_vmseq_vx_i32m1_b32(vbit, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vadj, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vadj, m_adj_even, vl);

        if (vlmax_used == 0) {
            vlmax_used = vl;
            vacc = vzero;
        }
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax_used);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlr);
    return __riscv_vmv_x_s_i32m1_i32(vs);
}
