/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6403
 * Dataset record id: teacher::codenet_b6a0f8f31f23af76_variant_a::skeleton_first_v1
 * sample_id: codenet_b6a0f8f31f23af76_variant_a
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
int reduce_after_stride_prune(const int *data, int n, const int *steps, int step_count, int *keep) {
    if (data == 0 || steps == 0 || keep == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step <= 0 || step >= n) {
            continue;
        }

        for (int idx = step; idx < n; idx += step) {
            int prev = idx - step;
            if (data[idx] <= data[prev] || keep[prev] == 0) {
                keep[idx] = 0;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if (keep[i]) {
            sum += data[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_after_stride_prune(const int *data, int n, const int *steps, int step_count, int *keep)
{
    if (data == 0 || steps == 0 || keep == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(keep + i, vone, vl);
        i += (int)vl;
    }

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step <= 0 || step >= n) {
            continue;
        }

        const long byte_stride = (long)step * (long)sizeof(int);
        int idx = step;
        while (idx < n) {
            const int prev_idx0 = idx - step;
            if (keep[prev_idx0] == 0) {
                while (idx < n) {
                    int remaining = (n - idx + step - 1) / step;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1(keep + idx, byte_stride, vzero, vl);
                    idx += (int)vl * step;
                }
                break;
            }

            int remaining = (n - idx + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vcur = __riscv_vlse32_v_i32m1(data + idx, byte_stride, vl);
            vint32m1_t vprev = __riscv_vlse32_v_i32m1(data + (idx - step), byte_stride, vl);
            vint32m1_t vkeep = __riscv_vlse32_v_i32m1(keep + idx, byte_stride, vl);

            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vcur, vprev, vl);
            vbool32_t m_k = __riscv_vmsne_vx_i32m1_b32(vkeep, 0, vl);
            vbool32_t m_cond = __riscv_vmand_mm_b32(m_gt, m_k, vl);

            vbool32_t m_fail = __riscv_vmnot_m_b32(m_cond, vl);
            vbool32_t m_prefix = __riscv_vmsbf_m_b32(m_fail, vl);
            vbool32_t m_keep = __riscv_vmand_mm_b32(m_cond, m_prefix, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m_keep, vl);
            __riscv_vsse32_v_i32m1(keep + idx, byte_stride, vout, vl);

            long first_fail = __riscv_vfirst_m_b32(m_fail, vl);
            idx += (int)vl * step;
            if (first_fail >= 0) {
                while (idx < n) {
                    int r2 = (n - idx + step - 1) / step;
                    size_t vl2 = __riscv_vsetvl_e32m1((size_t)r2);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl2);
                    __riscv_vsse32_v_i32m1(keep + idx, byte_stride, vz, vl2);
                    idx += (int)vl2 * step;
                }
                break;
            }
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= (size_t)n; i += vlmax) {
        vint32m1_t vdata = __riscv_vle32_v_i32m1(data + i, vlmax);
        vint32m1_t vkeep = __riscv_vle32_v_i32m1(keep + i, vlmax);
        vbool32_t m_keep = __riscv_vmsne_vx_i32m1_b32(vkeep, 0, vlmax);
        vbool32_t m_zero = __riscv_vmnot_m_b32(m_keep, vlmax);
        vint32m1_t vmasked = __riscv_vmerge_vxm_i32m1(vdata, 0, m_zero, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmasked, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (int j = (int)i; j < n; ++j) {
        if (keep[j]) {
            sum += data[j];
        }
    }

    return sum;
}
