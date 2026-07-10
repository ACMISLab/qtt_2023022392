/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5109
 * Dataset record id: teacher::codenet_c8ad098f5dd694e8_variant_a::grounded_direct_v1
 * sample_id: codenet_c8ad098f5dd694e8_variant_a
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
int stride_conditional_reduce(const int *arr, int n, int stride, int limit, int *mark) {
    if (arr == 0 || mark == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    int taken = 0;
    int out_idx = 0;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        int is_quad = 0;

        for (int x = 0; x <= 9; ++x) {
            if (x * 4 == v) {
                is_quad = 1;
                break;
            }
        }

        if (is_quad && v <= limit) {
            mark[out_idx] = 1;
            score += v;
            taken++;
        } else {
            mark[out_idx] = 0;
            if (v > limit) {
                score -= (v - limit);
            }
        }

        if ((out_idx & 1) == 1) {
            score += mark[out_idx];
        }

        out_idx++;
    }

    return score + taken;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *arr, int n, int stride, int limit, int *mark)
{
    if (arr == 0 || mark == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int out_idx = 0;
    while (out_idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - out_idx));
        vint32m1_t v = __riscv_vlse32_v_i32m1(
            arr + (ptrdiff_t)out_idx * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
        vbool32_t m_le36 = __riscv_vmsle_vx_i32m1_b32(v, 36, vl);
        vint32m1_t vmod = __riscv_vand_vx_i32m1(v, 3, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
        vbool32_t m_quad = __riscv_vmand_mm_b32(m_ge0, m_le36, vl);
        m_quad = __riscv_vmand_mm_b32(m_quad, m_mod0, vl);

        vbool32_t m_le_limit = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
        vbool32_t m_mark = __riscv_vmand_mm_b32(m_quad, m_le_limit, vl);

        vint32m1_t vmark = __riscv_vmerge_vvm_i32m1(vzero, vone, m_mark, vl);
        __riscv_vse32_v_i32m1(mark + out_idx, vmark, vl);

        vint32m1_t vret = __riscv_vmerge_vvm_i32m1(vzero, v, m_mark, vl);

        vbool32_t m_gt_limit = __riscv_vmsgt_vx_i32m1_b32(v, limit, vl);
        vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
        vint32m1_t vpen = __riscv_vsub_vv_i32m1(vlimit, v, vl);
        vint32m1_t vpen_m = __riscv_vmerge_vvm_i32m1(vzero, vpen, m_gt_limit, vl);
        vret = __riscv_vadd_vv_i32m1(vret, vpen_m, vl);

        vret = __riscv_vadd_vv_i32m1(vret, vmark, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vout = __riscv_vadd_vx_u32m1(vid, (uint32_t)out_idx, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vout, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);
        vbool32_t m_odd_mark = __riscv_vmand_mm_b32(m_odd, m_mark, vl);
        vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vzero, vone, m_odd_mark, vl);
        vret = __riscv_vadd_vv_i32m1(vret, vodd, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vret, vl);
        out_idx += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
