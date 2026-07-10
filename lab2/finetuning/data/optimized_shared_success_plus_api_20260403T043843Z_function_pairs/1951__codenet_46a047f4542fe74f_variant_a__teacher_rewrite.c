/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1951
 * Dataset record id: teacher::codenet_46a047f4542fe74f_variant_a::grounded_direct_v1
 * sample_id: codenet_46a047f4542fe74f_variant_a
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
int aggregate_strided_penalty(const int *values, int n, int *active, int *penalty) {
    int i, j;
    int groups = 0;
    int total_penalty = 0;

    for (i = 0; i < n; ++i) {
        active[i] = values[i] > 0 ? 1 : 0;
        penalty[i] = 0;
    }

    for (i = 1; i < n; ++i) {
        if (active[i] && values[i] >= values[i - 1]) {
            int step = i + 1;
            int pivot = values[i];
            groups++;

            for (j = i; j < n; j += step) {
                int current = *(values + j);
                if (!active[j]) {
                    continue;
                }

                if (current <= pivot) {
                    int delta = pivot - current + 1;
                    penalty[j] += delta;
                    total_penalty += delta;
                } else if (current - pivot > step) {
                    active[j] = 0;
                } else {
                    penalty[j] += 1;
                    total_penalty += 1;
                }
            }
        }
    }

    return total_penalty + groups;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int aggregate_strided_penalty(const int *values, int n, int *active, int *penalty)
{
    if (n <= 0) {
        return 0;
    }

    int groups = 0;

    {
        size_t idx = 0;
        while (idx < (size_t)n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n - idx);
            vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + idx), vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vvals, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vactive = __riscv_vmerge_vxm_i32m1(vzero, 1, mpos, vl);
            __riscv_vse32_v_i32m1((int32_t *)(active + idx), vactive, vl);
            __riscv_vse32_v_i32m1((int32_t *)(penalty + idx), vzero, vl);
            idx += vl;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (active[i] && values[i] >= values[i - 1]) {
            int step = i + 1;
            int pivot = values[i];
            int pivot1 = pivot + 1;
            ++groups;

            ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
            int j = i;
            while (j < n) {
                int remaining = n - j;
                int count = (remaining + step - 1) / step;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                const int32_t *base_val = (const int32_t *)(values + j);
                const int32_t *base_act = (const int32_t *)(active + j);
                const int32_t *base_pen = (const int32_t *)(penalty + j);

                vint32m1_t vcur = __riscv_vlse32_v_i32m1(base_val, stride, vl);
                vint32m1_t vact = __riscv_vlse32_v_i32m1(base_act, stride, vl);
                vint32m1_t vpen = __riscv_vlse32_v_i32m1(base_pen, stride, vl);

                vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vcur, pivot, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vcur, pivot, vl);

                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vcur, pivot, vl);
                vbool32_t m_diff_gt = __riscv_vmsgt_vx_i32m1_b32(vdiff, step, vl);

                vbool32_t m_clear = __riscv_vmand_mm_b32(m_gt, m_diff_gt, vl);
                m_clear = __riscv_vmand_mm_b32(m_clear, m_active, vl);

                vbool32_t m_add_delta = __riscv_vmand_mm_b32(m_le, m_active, vl);

                vbool32_t m_not_diff_gt = __riscv_vmnot_m_b32(m_diff_gt, vl);
                vbool32_t m_add_one = __riscv_vmand_mm_b32(m_gt, m_active, vl);
                m_add_one = __riscv_vmand_mm_b32(m_add_one, m_not_diff_gt, vl);

                vint32m1_t vpivot1 = __riscv_vmv_v_x_i32m1(pivot1, vl);
                vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vpivot1, vcur, vl);
                vpen = __riscv_vadd_vv_i32m1_m(m_add_delta, vpen, vdelta, vl);
                vpen = __riscv_vadd_vx_i32m1_m(m_add_one, vpen, 1, vl);

                vact = __riscv_vmerge_vxm_i32m1(vact, 0, m_clear, vl);

                __riscv_vsse32_v_i32m1((int32_t *)(penalty + j), stride, vpen, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(active + j), stride, vact, vl);

                j += (int)vl * step;
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    const size_t n_u = (size_t)n;
    size_t p = 0;
    for (; p + vlmax <= n_u; p += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(penalty + p), vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int total_penalty = __riscv_vmv_x_s_i32m1_i32(vtot);

    for (; p < n_u; ++p) {
        total_penalty += penalty[p];
    }

    return total_penalty + groups;
}
