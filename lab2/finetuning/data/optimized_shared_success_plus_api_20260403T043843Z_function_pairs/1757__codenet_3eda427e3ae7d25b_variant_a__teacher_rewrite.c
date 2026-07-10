/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1757
 * Dataset record id: teacher::codenet_3eda427e3ae7d25b_variant_a::grounded_direct_v1
 * sample_id: codenet_3eda427e3ae7d25b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int conditional_stride_reduce(const int *arr, int n, int stride, int bias) {
    int sum = 0;
    int positives = 0;
    if (stride <= 0) {
        stride = 1;
    }
    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        if (v > bias) {
            sum += v - bias;
            positives++;
        } else if (v < -bias) {
            sum -= (-v) - bias;
        } else {
            sum += v;
        }
        if ((i % (2 * stride)) == 0 && positives > 0) {
            sum -= positives;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_reduce(const int *arr, int n, int stride, int bias)
{
    if (stride <= 0) {
        stride = 1;
    }

    if (n <= 0) {
        return 0;
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int neg_bias = -bias;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base = arr + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, bias, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, neg_bias, vl);
        vbool32_t m_neg_eff = __riscv_vmand_mm_b32(m_neg, __riscv_vmnot_m_b32(m_pos, vl), vl);

        vint32m1_t vpos = __riscv_vsub_vx_i32m1(v, bias, vl);
        vint32m1_t vneg = __riscv_vadd_vx_i32m1(v, bias, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(v, vpos, m_pos, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, m_neg_eff, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);

        vuint32m1_t vcount = __riscv_vmv_v_x_u32m1((uint32_t)count, vl);
        vuint32m1_t vdiff = __riscv_vsub_vv_u32m1(vcount, vidx, vl);
        vuint32m1_t vparity = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
        vuint32m1_t vadd = __riscv_vsub_vv_u32m1(vone, vparity, vl);
        vuint32m1_t vnumer = __riscv_vadd_vv_u32m1(vdiff, vadd, vl);
        vuint32m1_t vcnt_even = __riscv_vsrl_vx_u32m1(vnumer, 1, vl);

        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t vpen_u = __riscv_vmerge_vvm_u32m1(vzero_u, vcnt_even, m_pos, vl);
        vint32m1_t vpen = __riscv_vreinterpret_v_u32m1_i32m1(vpen_u);

        vint32m1_t vterm = __riscv_vsub_vv_i32m1(vcontrib, vpen, vl);
        vint64m2_t vterm64 = __riscv_vwcvt_x_x_v_i64m2(vterm, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vterm64, vl);

        k += (int)vl;
    }

    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    int64_t sum = 0;
    __riscv_vse64_v_i64m1(&sum, vsum_red, 1);
    return (int)sum;
}
