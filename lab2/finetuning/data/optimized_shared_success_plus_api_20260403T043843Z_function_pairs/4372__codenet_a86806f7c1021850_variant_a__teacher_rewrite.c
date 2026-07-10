/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4372
 * Dataset record id: teacher::codenet_a86806f7c1021850_variant_a::grounded_direct_v1
 * sample_id: codenet_a86806f7c1021850_variant_a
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
int stride_blend_reduce(const int *h, const int *iv, int *out, int n, int split, int stride)
{
    if (h == 0 || iv == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (split < 0) {
        split = 0;
    } else if (split > n) {
        split = n;
    }

    for (int i = 0; i < n; ++i) {
        int src_pos = (i < split) ? (i * stride) : ((i - split) * stride);
        const int *src_ptr = (i < split) ? (h + src_pos) : (iv + src_pos);
        int v = *src_ptr;

        if ((i & 1) == 0) {
            v += (i % 7);
        } else if (v > 0) {
            v -= v / 3;
        } else {
            v += (i % 5);
        }

        out[i] = v;
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int cur = out[i];
        if (i > 0 && cur < out[i - 1]) {
            cur += (out[i - 1] - cur) / 2;
            out[i] = cur;
        }
        acc += cur;
    }

    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_blend_reduce(const int *h, const int *iv, int *out, int n, int split, int stride)
{
    if (h == 0 || iv == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (split < 0) {
        split = 0;
    } else if (split > n) {
        split = n;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    {
        int count = split;
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            const int *src = h + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)src, byte_stride, vl);

            vuint32m1_t vseq_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vseq = __riscv_vreinterpret_v_u32m1_i32m1(vseq_u);
            vint32m1_t vidx = __riscv_vadd_vx_i32m1(vseq, i, vl);

            vint32m1_t vpar = __riscv_vand_vx_i32m1(vidx, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);

            vint32m1_t mod7 = __riscv_vrem_vx_i32m1(vidx, 7, vl);
            vint32m1_t mod5 = __riscv_vrem_vx_i32m1(vidx, 5, vl);

            vint32m1_t v_even = __riscv_vadd_vv_i32m1(v, mod7, vl);

            vint32m1_t v_div3 = __riscv_vdiv_vx_i32m1(v, 3, vl);
            vint32m1_t v_pos = __riscv_vsub_vv_i32m1(v, v_div3, vl);
            vint32m1_t v_neg = __riscv_vadd_vv_i32m1(v, mod5, vl);
            vint32m1_t v_odd = __riscv_vmerge_vvm_i32m1(v_neg, v_pos, m_pos, vl);

            vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_odd, v_even, m_even, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), v_out, vl);
            i += (int)vl;
        }
    }

    {
        int count = n - split;
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            const int *src = iv + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)src, byte_stride, vl);

            vuint32m1_t vseq_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vseq = __riscv_vreinterpret_v_u32m1_i32m1(vseq_u);
            vint32m1_t vidx = __riscv_vadd_vx_i32m1(vseq, split + i, vl);

            vint32m1_t vpar = __riscv_vand_vx_i32m1(vidx, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);

            vint32m1_t mod7 = __riscv_vrem_vx_i32m1(vidx, 7, vl);
            vint32m1_t mod5 = __riscv_vrem_vx_i32m1(vidx, 5, vl);

            vint32m1_t v_even = __riscv_vadd_vv_i32m1(v, mod7, vl);

            vint32m1_t v_div3 = __riscv_vdiv_vx_i32m1(v, 3, vl);
            vint32m1_t v_pos = __riscv_vsub_vv_i32m1(v, v_div3, vl);
            vint32m1_t v_neg = __riscv_vadd_vv_i32m1(v, mod5, vl);
            vint32m1_t v_odd = __riscv_vmerge_vvm_i32m1(v_neg, v_pos, m_pos, vl);

            vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_odd, v_even, m_even, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + split + i), v_out, vl);
            i += (int)vl;
        }
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int cur = out[i];
        if (i > 0 && cur < out[i - 1]) {
            cur += (out[i - 1] - cur) / 2;
            out[i] = cur;
        }
        acc += cur;
    }

    return (int)acc;
}
