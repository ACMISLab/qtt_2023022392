/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6987
 * Dataset record id: teacher::codenet_9e44320d66ff3cac_variant_a::grounded_direct_v1
 * sample_id: codenet_9e44320d66ff3cac_variant_a
 * split: val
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
long stride_square_conditional_update(int *data, int length, int stride, int add_if_square, int sub_if_not) {
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long reduced = 0;
    for (int idx = 0; idx < length; idx += stride) {
        int v = data[idx];
        int x = (v < 0) ? -v : v;
        int is_square = (x == 0);

        for (int r = 1; (long)r * (long)r <= (long)x; ++r) {
            long sq = (long)r * (long)r;
            if (sq == (long)x) {
                is_square = 1;
                break;
            }
        }

        if (is_square) {
            data[idx] = v + add_if_square;
            reduced += (long)data[idx];
        } else {
            data[idx] = v - sub_if_not;
            if (((idx / stride) & 1) == 0) {
                reduced += (long)data[idx];
            } else {
                reduced -= (long)data[idx];
            }
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long stride_square_conditional_update(int *data, int length, int stride, int add_if_square, int sub_if_not)
{
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = (length + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (count <= 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    __riscv_vsetvl_e64m2(vl);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    for (int i = 0; i < count; i += (int)vl) {
        unsigned int rem = (unsigned int)(count - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m, data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t mnegv = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vnegv = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vnegv, mnegv, vl);
        vbool32_t m_nonneg = __riscv_vmsge_vx_i32m1_b32(vabs, 0, vl);

        vfloat32m1_t xf = __riscv_vfcvt_f_x_v_f32m1(vabs, vl);
        vfloat32m1_t xs = __riscv_vfsqrt_v_f32m1(xf, vl);
        vint32m1_t vr = __riscv_vfcvt_x_f_v_i32m1(xs, vl);

        vint32m1_t vr2 = __riscv_vmul_vv_i32m1(vr, vr, vl);
        vint32m1_t vrp1 = __riscv_vadd_vx_i32m1(vr, 1, vl);
        vint32m1_t vrp1sq = __riscv_vmul_vv_i32m1(vrp1, vrp1, vl);

        vbool32_t meq0 = __riscv_vmseq_vx_i32m1_b32(vabs, 0, vl);
        vbool32_t meq2 = __riscv_vmseq_vv_i32m1_b32(vr2, vabs, vl);
        vbool32_t meq3 = __riscv_vmseq_vv_i32m1_b32(vrp1sq, vabs, vl);
        vbool32_t msq = __riscv_vmor_mm_b32(__riscv_vmor_mm_b32(meq0, meq2, vl), meq3, vl);
        msq = __riscv_vmand_mm_b32(msq, m_nonneg, vl);
        msq = __riscv_vmand_mm_b32(msq, m, vl);

        vint32m1_t v_add = __riscv_vadd_vx_i32m1(vs, add_if_square, vl);
        vint32m1_t v_sub = __riscv_vsub_vx_i32m1(vs, sub_if_not, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v_sub, v_add, msq, vl);

        __riscv_vsse32_v_i32m1_m(m, data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vnew, vl);

        vuint32m1_t viter = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(viter, 1U, vl);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0U, vl);

        vbool32_t mplus = __riscv_vmor_mm_b32(msq, meven, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vnew, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vnew, mplus, vl);

        __riscv_vsetvl_e64m2(vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m, vacc, v64, vl);
    }

    __riscv_vsetvl_e64m2(vl);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl);
    return (long)__riscv_vmv_x_s_i64m1_i64(vred);
}
