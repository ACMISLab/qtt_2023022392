/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4243
 * Dataset record id: teacher::codenet_a300d1278264cd7f_variant_a::grounded_direct_v1
 * sample_id: codenet_a300d1278264cd7f_variant_a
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
int stride_masked_penalty(const int *values, int n, int *mask, int *penalty) {
    int total_penalty = 0;

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
        penalty[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int pivot = values[i];
        int step = (pivot >= 0 ? pivot : -pivot) % 7 + 1;

        if (mask[i] == 0 || pivot <= 0) {
            continue;
        }

        int local_penalty = 0;
        for (int j = i + step; j < n; j += step) {
            int current = *(values + j);
            if (current >= pivot) {
                *(mask + j) = 0;
            } else {
                int gap = pivot - current;
                penalty[j] += gap;
                local_penalty += gap;
            }
        }

        penalty[i] += local_penalty;
        total_penalty += local_penalty;
    }

    return total_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_masked_penalty(const int *values, int n, int *mask, int *penalty)
{
    int total_penalty = 0;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(mask + i, ones, vl);
        __riscv_vse32_v_i32m1(penalty + i, zeros, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int pivot = values[i];
        int step = (pivot >= 0 ? pivot : -pivot) % 7 + 1;

        if (mask[i] == 0 || pivot <= 0) {
            continue;
        }

        int local_penalty = 0;
        int j = i + step;
        if (j < n) {
            int remaining = (n - j + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot, vl);
            vint32m1_t vacc = vzero;
            const ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

            while (remaining > 0) {
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

                vint32m1_t vcur = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)(values + j), stride, vl);
                vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vcur, pivot, vl);
                vint32m1_t vgap_base = __riscv_vsub_vv_i32m1(vpivot, vcur, vl);
                vint32m1_t vgap = __riscv_vmerge_vvm_i32m1(vzero, vgap_base, mlt, vl);

                vint32m1_t vpen = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)(penalty + j), stride, vl);
                vpen = __riscv_vadd_vv_i32m1(vpen, vgap, vl);
                __riscv_vsse32_v_i32m1_m(m, (int32_t *)(penalty + j), stride, vpen, vl);

                vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vcur, pivot, vl);
                vint32m1_t vmask_old = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)(mask + j), stride, vl);
                vint32m1_t vmask_new = __riscv_vmerge_vvm_i32m1(vmask_old, vzero, mge, vl);
                __riscv_vsse32_v_i32m1_m(m, (int32_t *)(mask + j), stride, vmask_new, vl);

                vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vgap, vl);

                remaining -= (int)vl;
                j += step * (int)vl;
            }

            const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vl);
            local_penalty = __riscv_vmv_x_s_i32m1_i32(vsum);
        }

        penalty[i] += local_penalty;
        total_penalty += local_penalty;
    }

    return total_penalty;
}
