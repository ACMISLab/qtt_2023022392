/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1367
 * Dataset record id: teacher::codenet_31120037400f90b0_variant_a::grounded_direct_v1
 * sample_id: codenet_31120037400f90b0_variant_a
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
int accumulate_sparse_popcount_score(const unsigned int *data, int length, int stride, int threshold)
{
    int score = 0;
    int i;

    if (data == 0 || length <= 0 || stride <= 0)
        return 0;

    for (i = 0; i < length; i += stride)
    {
        unsigned int v = *(data + i);
        int bits = 0;
        int b;

        for (b = 0; b < 32; ++b)
        {
            if ((v >> b) & 1u)
                bits += 1;
        }

        if (bits >= threshold)
            score += bits * (i + 1);
        else
            score -= (threshold - bits);
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_sparse_popcount_score(const unsigned int *data, int length, int stride, int threshold)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));

        const uint32_t *base = (const uint32_t *)(const void *)(data + (size_t)j * (size_t)stride);
        vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);

        vuint32m1_t t = __riscv_vsrl_vx_u32m1(v, 1, vl);
        t = __riscv_vand_vx_u32m1(t, 0x55555555u, vl);
        v = __riscv_vsub_vv_u32m1(v, t, vl);

        t = __riscv_vand_vx_u32m1(v, 0x33333333u, vl);
        vuint32m1_t t2 = __riscv_vsrl_vx_u32m1(v, 2, vl);
        t2 = __riscv_vand_vx_u32m1(t2, 0x33333333u, vl);
        v = __riscv_vadd_vv_u32m1(t, t2, vl);

        t = __riscv_vsrl_vx_u32m1(v, 4, vl);
        v = __riscv_vadd_vv_u32m1(v, t, vl);
        v = __riscv_vand_vx_u32m1(v, 0x0f0f0f0fu, vl);

        t = __riscv_vsrl_vx_u32m1(v, 8, vl);
        v = __riscv_vadd_vv_u32m1(v, t, vl);

        t = __riscv_vsrl_vx_u32m1(v, 16, vl);
        v = __riscv_vadd_vv_u32m1(v, t, vl);

        vuint32m1_t vbits_u = __riscv_vand_vx_u32m1(v, 0x3fu, vl);
        vint32m1_t vbits = __riscv_vreinterpret_v_u32m1_i32m1(vbits_u);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vjv = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        vuint32m1_t vi1_u = __riscv_vmul_vx_u32m1(vjv, (uint32_t)stride, vl);
        vi1_u = __riscv_vadd_vx_u32m1(vi1_u, 1u, vl);
        vint32m1_t vi1 = __riscv_vreinterpret_v_u32m1_i32m1(vi1_u);

        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vbits, threshold, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vbits, vi1, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vbits, threshold, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vdelta, vprod, m_ge, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
