/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3293
 * Dataset record id: teacher::codenet_7d25b44f9485b23b_variant_a::grounded_direct_v1
 * sample_id: codenet_7d25b44f9485b23b_variant_a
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
int build_stride_profile(const int *data, int n, int stride, int profile[5]) {
    int bins[5] = {0, 0, 0, 0, 0};

    if (data == 0 || n <= 0) {
        if (profile) {
            for (int i = 0; i < 5; ++i) {
                profile[i] = 0;
            }
        }
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    const int *end = data + n;
    for (const int *p = data; p < end; p += stride) {
        int v = *p;
        if (v < 0) {
            bins[0]++;
        } else if (v == 0) {
            bins[1]++;
        } else if ((v & 1) == 0) {
            bins[2]++;
        } else if (v > 63) {
            bins[3]++;
        } else {
            bins[4]++;
        }
    }

    bins[2] /= 2;

    int groups = bins[0];
    for (int i = 1; i < 5; ++i) {
        if (bins[i] < groups) {
            groups = bins[i];
        }
    }

    if (profile) {
        for (int i = 0; i < 5; ++i) {
            profile[i] = bins[i];
        }
    }

    return groups;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_profile(const int *data, int n, int stride, int profile[5])
{
    int bins[5] = {0, 0, 0, 0, 0};

    if (data == 0 || n <= 0) {
        if (profile) {
            for (int i = 0; i < 5; ++i) {
                profile[i] = 0;
            }
        }
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1(~(size_t)0);
    vuint32m1_t acc0 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t acc1 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t acc2 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t acc3 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t acc4 = __riscv_vmv_v_x_u32m1(0, vlmax);

    int i = 0;
    int vlmax_i = (int)vlmax;
    for (; i + vlmax_i <= count; i += vlmax_i) {
        size_t vl = vlmax;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * stride, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_nonpos = __riscv_vmor_mm_b32(m_neg, m_zero, vl);
        vbool32_t m_pos = __riscv_vmnot_m_b32(m_nonpos, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vs, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_oddpos = __riscv_vmand_mm_b32(m_pos, __riscv_vmnot_m_b32(m_even, vl), vl);

        vbool32_t m_lt64 = __riscv_vmslt_vx_i32m1_b32(vs, 64, vl);
        vbool32_t m_ge64 = __riscv_vmnot_m_b32(m_lt64, vl);

        vbool32_t m_bin2 = __riscv_vmand_mm_b32(m_pos, m_even, vl);
        vbool32_t m_bin3 = __riscv_vmand_mm_b32(m_oddpos, m_ge64, vl);
        vbool32_t m_bin4 = __riscv_vmand_mm_b32(m_oddpos, m_lt64, vl);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);

        acc0 = __riscv_vadd_vv_u32m1(acc0, __riscv_vmerge_vvm_u32m1(vzero, vone, m_neg, vl), vl);
        acc1 = __riscv_vadd_vv_u32m1(acc1, __riscv_vmerge_vvm_u32m1(vzero, vone, m_zero, vl), vl);
        acc2 = __riscv_vadd_vv_u32m1(acc2, __riscv_vmerge_vvm_u32m1(vzero, vone, m_bin2, vl), vl);
        acc3 = __riscv_vadd_vv_u32m1(acc3, __riscv_vmerge_vvm_u32m1(vzero, vone, m_bin3, vl), vl);
        acc4 = __riscv_vadd_vv_u32m1(acc4, __riscv_vmerge_vvm_u32m1(vzero, vone, m_bin4, vl), vl);
    }

    vuint32m1_t vac0 = __riscv_vmv_v_x_u32m1(0, vlmax);
    uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    __riscv_vse32_v_u32m1(&b0, __riscv_vredsum_vs_u32m1_u32m1(acc0, vac0, vlmax), 1);
    __riscv_vse32_v_u32m1(&b1, __riscv_vredsum_vs_u32m1_u32m1(acc1, vac0, vlmax), 1);
    __riscv_vse32_v_u32m1(&b2, __riscv_vredsum_vs_u32m1_u32m1(acc2, vac0, vlmax), 1);
    __riscv_vse32_v_u32m1(&b3, __riscv_vredsum_vs_u32m1_u32m1(acc3, vac0, vlmax), 1);
    __riscv_vse32_v_u32m1(&b4, __riscv_vredsum_vs_u32m1_u32m1(acc4, vac0, vlmax), 1);

    for (; i < count; ++i) {
        int v = data[(ptrdiff_t)i * stride];
        if (v < 0) {
            ++b0;
        } else if (v == 0) {
            ++b1;
        } else if ((v & 1) == 0) {
            ++b2;
        } else if (v > 63) {
            ++b3;
        } else {
            ++b4;
        }
    }

    bins[0] = (int)b0;
    bins[1] = (int)b1;
    bins[2] = (int)b2;
    bins[3] = (int)b3;
    bins[4] = (int)b4;

    bins[2] /= 2;

    int groups = bins[0];
    for (int i = 1; i < 5; ++i) {
        if (bins[i] < groups) {
            groups = bins[i];
        }
    }

    if (profile) {
        for (int i = 0; i < 5; ++i) {
            profile[i] = bins[i];
        }
    }

    return groups;
}
