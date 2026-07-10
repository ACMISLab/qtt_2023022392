/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2920
 * Dataset record id: teacher::codenet_6bd109d72ef7734e_variant_a::grounded_direct_v1
 * sample_id: codenet_6bd109d72ef7734e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long cond_strided_fold(const int *arr, int n, int left, int right, int stride, int gate) {
    long long acc = 0;
    if (arr == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (left < 0) {
        left = 0;
    }
    if (right > n) {
        right = n;
    }
    if (left >= right) {
        return 0;
    }

    while (left < right) {
        int x = *(arr + left);
        if (x >= gate) {
            acc += (long long)x;
        } else if ((left & 1) == 0) {
            acc -= (long long)(gate - x);
        }

        left += stride;
        if (left >= right) {
            break;
        }

        right -= stride;
        if (right < left) {
            break;
        }

        {
            int y = *(arr + right);
            if ((right % 3) == 1) {
                acc += (long long)y * 2;
            } else if (y < gate) {
                acc += (long long)(gate - y);
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long cond_strided_fold(const int *arr, int n, int left, int right, int stride, int gate)
{
    long long acc = 0;
    if (arr == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (left < 0) {
        left = 0;
    }
    if (right > n) {
        right = n;
    }
    if (left >= right) {
        return 0;
    }

    const long long span = (long long)right - (long long)left;
    const long long step2 = (long long)stride * 2LL;
    int pair_count = (int)(span / step2);

    if (pair_count > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const ptrdiff_t neg_byte_stride = -byte_stride;

        const int *pL = arr + left;
        const int *pR = arr + (right - stride);
        int baseL = left;
        int baseR = right - stride;

        int remaining = pair_count;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        const size_t vlmax = vl;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vx = __riscv_vlse32_v_i32m1(pL, byte_stride, vl);
            vint32m1_t vy = __riscv_vlse32_v_i32m1(pR, neg_byte_stride, vl);

            vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vl);
            vint64m2_t vy64 = __riscv_vsext_vf2_i64m2(vy, vl);

            vbool32_t m_x_lt = __riscv_vmslt_vx_i32m1_b32(vx, gate, vl);
            vbool32_t m_x_ge = __riscv_vmnot_m_b32(m_x_lt, vl);

            vuint32m1_t vj = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vstep = __riscv_vmul_vx_u32m1(vj, (uint32_t)stride, vl);

            vuint32m1_t vidxL = __riscv_vadd_vx_u32m1(vstep, (uint32_t)baseL, vl);
            vuint32m1_t vidxL1 = __riscv_vand_vx_u32m1(vidxL, 1u, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vidxL1, 0u, vl);
            vbool32_t m_left_neg = __riscv_vmand_mm_b32(m_x_lt, m_even, vl);

            vint64m2_t contrib_left = __riscv_vmerge_vxm_i64m2(vx64, 0, m_x_ge, vl);
            vint64m2_t x_minus_gate = __riscv_vsub_vx_i64m2(vx64, gate, vl);
            x_minus_gate = __riscv_vmerge_vxm_i64m2(x_minus_gate, 0, m_left_neg, vl);
            contrib_left = __riscv_vadd_vv_i64m2(contrib_left, x_minus_gate, vl);

            vuint32m1_t vidxR = __riscv_vrsub_vx_u32m1(vstep, (uint32_t)baseR, vl);
            vuint32m1_t vidxRmod = __riscv_vremu_vx_u32m1(vidxR, 3u, vl);
            vbool32_t m_mod1 = __riscv_vmseq_vx_u32m1_b32(vidxRmod, 1u, vl);

            vbool32_t m_y_lt = __riscv_vmslt_vx_i32m1_b32(vy, gate, vl);
            vbool32_t m_not_mod1 = __riscv_vmnot_m_b32(m_mod1, vl);
            vbool32_t m_gate_minus = __riscv_vmand_mm_b32(m_not_mod1, m_y_lt, vl);

            vint64m2_t contrib_right = __riscv_vmerge_vxm_i64m2(__riscv_vmul_vx_i64m2(vy64, 2, vl), 0, m_mod1, vl);
            vint64m2_t gate_minus_y = __riscv_vrsub_vx_i64m2(vy64, gate, vl);
            gate_minus_y = __riscv_vmerge_vxm_i64m2(gate_minus_y, 0, m_gate_minus, vl);
            contrib_right = __riscv_vadd_vv_i64m2(contrib_right, gate_minus_y, vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vadd_vv_i64m2(contrib_left, contrib_right, vl), vl);

            const ptrdiff_t adv = (ptrdiff_t)vl * (ptrdiff_t)stride;
            pL += adv;
            pR -= adv;
            baseL += (int)vl * stride;
            baseR -= (int)vl * stride;
            remaining -= (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t red0 = 0;
        __riscv_vse64_v_i64m1(&red0, vred, 1);
        acc += (long long)red0;
    }

    int lcur = left + pair_count * stride;
    int rcur = right - pair_count * stride;
    if (lcur < rcur) {
        int x = arr[lcur];
        if (x >= gate) {
            acc += (long long)x;
        } else if ((lcur & 1) == 0) {
            acc -= (long long)(gate - x);
        }
    }

    return acc;
}
