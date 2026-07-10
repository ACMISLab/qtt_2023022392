/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3319
 * Dataset record id: teacher::codenet_7e0306d57bee6859_variant_a::grounded_direct_v1
 * sample_id: codenet_7e0306d57bee6859_variant_a
 * split: train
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
int strided_agreement_score(const int *a, const int *b, int length, int stride, int tolerance) {
    if (a == 0 || b == 0 || length <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    int score = 0;
    int streak = 0;
    int idx = 0;

    for (int i = 0; i < length; ++i, idx += stride) {
        int diff = a[idx] - b[idx];
        if (diff < 0) {
            diff = -diff;
        }

        if (diff <= tolerance) {
            ++streak;
            score += 1;
            if (streak >= 3) {
                score += 1;
            }
        } else {
            if (diff > tolerance * 3) {
                score -= 2;
            } else {
                score -= 1;
            }
            streak = 0;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_agreement_score(const int *a, const int *b, int length, int stride, int tolerance)
{
    if (a == 0 || b == 0 || length <= 0 || stride <= 0 || tolerance < 0) {
        return 0;
    }

    int high_penalty_threshold = tolerance * 3;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vmone = __riscv_vmv_v_x_i32m1(-1, vlmax);
    const vint32m1_t vmtwo = __riscv_vmv_v_x_i32m1(-2, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int prev1 = 0;
    int prev2 = 0;

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const int *pa = a + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *pb = b + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)pa, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)pb, byte_stride, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);

        vbool32_t m_good = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);
        vbool32_t m_severe = __riscv_vmsgt_vx_i32m1_b32(vabs, high_penalty_threshold, vl);
        vbool32_t m_bad = __riscv_vmnot_m_b32(m_good, vl);
        vbool32_t m_mild = __riscv_vmand_mm_b32(m_bad, __riscv_vmnot_m_b32(m_severe, vl), vl);

        vint32m1_t g = __riscv_vmerge_vvm_i32m1(vzero, vone, m_good, vl);
        vint32m1_t g1 = __riscv_vslide1up_vx_i32m1(g, prev1, vl);
        vint32m1_t g2 = __riscv_vslide1up_vx_i32m1(g1, prev2, vl);
        vint32m1_t triple = __riscv_vand_vv_i32m1(__riscv_vand_vv_i32m1(g, g1, vl), g2, vl);

        vint32m1_t mild = __riscv_vmerge_vvm_i32m1(vzero, vmone, m_mild, vl);
        vint32m1_t severe = __riscv_vmerge_vvm_i32m1(vzero, vmtwo, m_severe, vl);

        vint32m1_t vscore = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(g, mild, vl), severe, vl);
        vscore = __riscv_vadd_vv_i32m1(vscore, triple, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vscore, vl);

        int last = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(g, (size_t)(vl - 1), vl));
        int second_last = prev1;
        if (vl >= 2) {
            second_last = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(g, (size_t)(vl - 2), vl));
        }

        prev2 = second_last;
        prev1 = last;
        i += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, red, 1);
    return (int)out;
}
