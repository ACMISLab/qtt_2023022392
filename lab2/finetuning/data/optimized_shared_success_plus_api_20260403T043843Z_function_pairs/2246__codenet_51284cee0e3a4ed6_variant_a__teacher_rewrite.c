/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2246
 * Dataset record id: teacher::codenet_51284cee0e3a4ed6_variant_a::grounded_direct_v1
 * sample_id: codenet_51284cee0e3a4ed6_variant_a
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
int digit_stride_filter_sum(const int *input, int n, int stride, int min_digits, int *digit_hits) {
    int i = 0;
    int acc = 0;

    if (!input || !digit_hits || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int v = *(input + i);
        long long m = v;
        int digits = 1;
        int slot;

        if (m < 0) {
            m = -m;
        }

        while (m >= 10) {
            m /= 10;
            ++digits;
        }

        slot = (digits < 10) ? digits : 9;
        if (digits >= min_digits) {
            digit_hits[slot] += 1;
            acc += v;
        } else if (((i / stride) & 1) == 0) {
            digit_hits[0] += 1;
            acc -= v;
        }

        i += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_stride_filter_sum(const int *input, int n, int stride, int min_digits,
                            int *digit_hits)
{
    if (!input || !digit_hits || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < count; idx += (int)vlmax) {
        size_t remaining = (size_t)(count - idx);
        vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const int32_t *base =
            (const int32_t *)(input + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_act, base, byte_stride, vlmax);

        vint32m1_t vsign = __riscv_vsra_vx_i32m1(v, 31, vlmax);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, vsign, vlmax),
                                                vsign, vlmax);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vlmax);
        vbool32_t mintmin = __riscv_vmslt_vx_i32m1_b32(vabs, 0, vlmax);

        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10, vlmax),
                                         digits, 1, vlmax);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100, vlmax),
                                         digits, 1, vlmax);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000, vlmax),
                                         digits, 1, vlmax);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10000, vlmax),
                                         digits, 1, vlmax);
        digits = __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100000, vlmax),
                                         digits, 1, vlmax);
        digits =
            __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vlmax),
                                    digits, 1, vlmax);
        digits =
            __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vlmax),
                                    digits, 1, vlmax);
        digits =
            __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vlmax),
                                    digits, 1, vlmax);
        digits =
            __riscv_vadd_vx_i32m1_m(__riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vlmax),
                                    digits, 1, vlmax);
        digits = __riscv_vadd_vx_i32m1_m(mintmin, digits, 9, vlmax);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(digits, min_digits, vlmax);
        vbool32_t m_ge_act = __riscv_vmand_mm_b32(m_ge, m_act, vlmax);

        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vlmax);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, (uint32_t)(idx & 1), vlmax);
        vbool32_t m_else = __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_ge, vlmax),
                                                vlmax);
        m_else = __riscv_vmand_mm_b32(m_else, m_act, vlmax);

        vacc = __riscv_vadd_vv_i32m1_m(m_ge_act, vacc, v, vlmax);
        vacc = __riscv_vsub_vv_i32m1_m(m_else, vacc, v, vlmax);

        digit_hits[0] += (int)__riscv_vcpop_m_b32(m_else, vlmax);

        vbool32_t mbin;
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 1, vlmax),
                                    vlmax);
        digit_hits[1] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 2, vlmax),
                                    vlmax);
        digit_hits[2] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 3, vlmax),
                                    vlmax);
        digit_hits[3] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 4, vlmax),
                                    vlmax);
        digit_hits[4] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 5, vlmax),
                                    vlmax);
        digit_hits[5] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 6, vlmax),
                                    vlmax);
        digit_hits[6] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 7, vlmax),
                                    vlmax);
        digit_hits[7] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmseq_vx_i32m1_b32(digits, 8, vlmax),
                                    vlmax);
        digit_hits[8] += (int)__riscv_vcpop_m_b32(mbin, vlmax);

        mbin = __riscv_vmand_mm_b32(m_ge_act, __riscv_vmsge_vx_i32m1_b32(digits, 9, vlmax),
                                    vlmax);
        digit_hits[9] += (int)__riscv_vcpop_m_b32(mbin, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t acc = 0;
    __riscv_vse32_v_i32m1(&acc, vred, 1);
    return (int)acc;
}
