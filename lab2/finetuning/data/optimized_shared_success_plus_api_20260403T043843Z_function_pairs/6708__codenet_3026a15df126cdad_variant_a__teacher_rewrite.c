/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6708
 * Dataset record id: teacher::codenet_3026a15df126cdad_variant_a::grounded_direct_v1
 * sample_id: codenet_3026a15df126cdad_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int score_strided_alignment(const int *a, const int *b, int count, int stride, int tolerance) {
    if (a == 0 || b == 0 || count <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    int score = 0;
    for (int i = 0; i < count; ++i) {
        int idx = i * stride;
        int va = *(a + idx);
        int vb = *(b + idx);
        int diff = va - vb;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff <= tolerance) {
            score += 1;
        } else if (va > vb) {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_alignment(const int *a, const int *b, int count, int stride, int tolerance)
{
    if (a == 0 || b == 0 || count <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    const int32_t *pa = (const int32_t *)a;
    const int32_t *pb = (const int32_t *)b;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int32_t *base_a = pa + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int32_t *base_b = pb + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t va = __riscv_vlse32_v_i32m1(base_a, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base_b, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vdiff, (int32_t)0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, neg, vl);

        vbool32_t gt_tol = __riscv_vmsgt_vx_i32m1_b32(vabs, (int32_t)tolerance, vl);
        vbool32_t a_gt_b = __riscv_vmsgt_vv_i32m1_b32(va, vb, vl);
        vbool32_t dec_m = __riscv_vmand_mm_b32(gt_tol, a_gt_b, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);

        vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vone, vzero, gt_tol, vl);
        vint32m1_t vdec = __riscv_vmerge_vvm_i32m1(vzero, vminus1, dec_m, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vdec, vl);

        i += (int)vl;
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero2, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
