/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6704
 * Dataset record id: teacher::codenet_2e816cc4ab7277ad_variant_a::grounded_direct_v1
 * sample_id: codenet_2e816cc4ab7277ad_variant_a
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
int compute_strided_match_score(const int *x, const int *y, int n, int stride, int mismatch_penalty) {
    if (x == 0 || y == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    int streak = 0;

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int xv = *(x + idx);
        int yv = *(y + idx);
        int diff = xv - yv;

        if (diff == 0) {
            streak += 1;
            score += 1;
            if (streak >= 3) {
                score += 1;
            }
        } else {
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > mismatch_penalty) {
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
int compute_strided_match_score(const int *x, const int *y, int n, int stride, int mismatch_penalty)
{
    if (x == 0 || y == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int32_t prev1 = 0;
    int32_t prev2 = 0;

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

    const int all_mismatches_big = (mismatch_penalty < 0);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *x_base = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *y_base = (const int32_t *)(y + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t vx = __riscv_vlse32_v_i32m1(x_base, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(y_base, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vx, vy, vl);
        vbool32_t m_match = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vm = __riscv_vmerge_vxm_i32m1(vzero, 1, m_match, vl);

        vint32m1_t vm1 = __riscv_vslide1up_vx_i32m1(vm, prev1, vl);
        vint32m1_t vm2 = __riscv_vslide1up_vx_i32m1(vm1, prev2, vl);
        vint32m1_t vbonus = __riscv_vand_vv_i32m1(vm, __riscv_vand_vv_i32m1(vm1, vm2, vl), vl);

        vint32m1_t vmismatch = __riscv_vsub_vv_i32m1(vone, vm, vl);

        vint32m1_t vmismatch_big;
        if (all_mismatches_big) {
            vmismatch_big = vmismatch;
        } else {
            vint32m1_t vnegdiff = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
            vbool32_t m_big_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, mismatch_penalty, vl);
            vbool32_t m_big_neg = __riscv_vmsgt_vx_i32m1_b32(vnegdiff, mismatch_penalty, vl);
            vbool32_t m_big = __riscv_vmor_mm_b32(m_big_pos, m_big_neg, vl);
            vint32m1_t vbig = __riscv_vmerge_vxm_i32m1(vzero, 1, m_big, vl);
            vmismatch_big = __riscv_vand_vv_i32m1(vmismatch, vbig, vl);
        }

        vint32m1_t vscore = __riscv_vadd_vv_i32m1(vm, vbonus, vl);
        vscore = __riscv_vsub_vv_i32m1(vscore, vmismatch, vl);
        vscore = __riscv_vsub_vv_i32m1(vscore, vmismatch_big, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vscore, vl);

        int32_t last1;
        int32_t last2;
        if (vl == 1) {
            last1 = __riscv_vmv_x_s_i32m1_i32(vm);
            last2 = prev1;
        } else {
            vint32m1_t v_last1 = __riscv_vslidedown_vx_i32m1(vm, (size_t)(vl - 1), vl);
            vint32m1_t v_last2 = __riscv_vslidedown_vx_i32m1(vm, (size_t)(vl - 2), vl);
            last1 = __riscv_vmv_x_s_i32m1_i32(v_last1);
            last2 = __riscv_vmv_x_s_i32m1_i32(v_last2);
        }
        prev2 = last2;
        prev1 = last1;

        i += (int)vl;
    }

    vint32m1_t vzero0 = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero0, vl0);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
