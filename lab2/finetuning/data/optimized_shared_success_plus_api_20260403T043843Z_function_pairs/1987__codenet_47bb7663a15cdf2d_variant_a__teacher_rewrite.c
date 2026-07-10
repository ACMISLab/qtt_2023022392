/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1987
 * Dataset record id: teacher::codenet_47bb7663a15cdf2d_variant_a::grounded_direct_v1
 * sample_id: codenet_47bb7663a15cdf2d_variant_a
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
int strided_mismatch_penalty(const int *a, const int *b, int length, int stride, int tolerance)
{
    int i = 0;
    int penalty = 0;

    if (length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        int idx = i * stride;
        int diff = a[idx] - b[idx];

        if (diff < 0) {
            diff = -diff;
        }

        if (diff > tolerance) {
            penalty += diff - tolerance;
        } else if (a[idx] != b[idx]) {
            penalty += 1;
        }

        i++;
    }

    return penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_mismatch_penalty(const int *a, const int *b, int length, int stride, int tolerance)
{
    if (length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        const int *pa = a + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *pb = b + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)pa, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)pb, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
        vbool32_t mne = __riscv_vmsne_vv_i32m1_b32(va, vb, vl);
        vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);
        vbool32_t msmall = __riscv_vmand_mm_b32(mne, mle, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vgt = __riscv_vsub_vx_i32m1(vabs, tolerance, vl);
        vcontrib = __riscv_vadd_vv_i32m1_m(mgt, vcontrib, vgt, vl);
        vcontrib = __riscv_vadd_vx_i32m1_m(msmall, vcontrib, 1, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t mall = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vl);
        vacc = __riscv_vadd_vv_i32m1_m(mall, vacc, vcontrib, vl);

        i += (int)vl;
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero2, vlmax);
    int penalty = __riscv_vmv_x_s_i32m1_i32(vred);

    return penalty;
}
