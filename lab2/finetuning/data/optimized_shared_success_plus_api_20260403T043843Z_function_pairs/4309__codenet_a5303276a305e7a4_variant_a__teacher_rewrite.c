/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4309
 * Dataset record id: teacher::codenet_a5303276a305e7a4_variant_a::grounded_direct_v1
 * sample_id: codenet_a5303276a305e7a4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int stride_condition_reduce(float *values, int *mask, int n, float alpha) {
    if (values == 0 || mask == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }

        float pivot = values[i];
        int step = i + 2;
        for (int j = i + step; j < n; j += step) {
            float candidate = values[j] - alpha * pivot;
            if (candidate > pivot * 0.2f) {
                values[j] = candidate;
            } else {
                values[j] = 0.0f;
                mask[j] = 0;
            }
        }
    }

    float sum = 0.0f;
    int active = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i] != 0) {
            sum += values[i];
            ++active;
        }
    }

    if (active == 0) {
        return 0;
    }

    float mean = sum / (float)active;
    for (int i = 0; i < n; ++i) {
        if (mask[i] != 0 && values[i] < 0.5f * mean) {
            values[i] = 0.0f;
            mask[i] = 0;
        }
    }

    active = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i] != 0) {
            ++active;
        }
    }

    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_condition_reduce(float *values, int *mask, int n, float alpha)
{
    if (values == 0 || mask == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }

        float pivot = values[i];
        float bias = -alpha * pivot;
        float threshold = pivot * 0.2f;
        int step = i + 2;
        int start = i + step;
        if (start >= n) {
            continue;
        }

        int total = ((n - 1 - start) / step) + 1;
        ptrdiff_t v_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);
        ptrdiff_t m_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        int processed = 0;
        while (processed < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - processed));
            float *vp = values + start + processed * step;
            int *mp = mask + start + processed * step;

            vfloat32m1_t vvals = __riscv_vlse32_v_f32m1(vp, v_stride, vl);
            vfloat32m1_t vcand = __riscv_vfadd_vf_f32m1(vvals, bias, vl);
            vbool32_t m_keep = __riscv_vmfgt_vf_f32m1_b32(vcand, threshold, vl);

            vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero_f, vcand, m_keep, vl);
            __riscv_vsse32_v_f32m1(vp, v_stride, vout, vl);

            vbool32_t m_clear = __riscv_vmnot_m_b32(m_keep, vl);
            vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1_m(m_clear, (int32_t *)mp, m_stride, vzero_i, vl);

            processed += (int)vl;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t vsum_acc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vcount_acc = __riscv_vmv_v_x_u32m1(0, vlmax);
    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vl);
        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
        vfloat32m1_t vv = __riscv_vle32_v_f32m1(values + i, vl);

        vsum_acc = __riscv_vfadd_vv_f32m1_m(m_active, vsum_acc, vv, vl);
        vcount_acc = __riscv_vadd_vx_u32m1_m(m_active, vcount_acc, 1u, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    float sum =
        __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum_acc, vzero_f, vlmax));
    int active = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vcount_acc, vzero_u32, vlmax));

    if (active == 0) {
        return 0;
    }

    float mean = sum / (float)active;
    float half_mean = 0.5f * mean;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vl);
        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
        vfloat32m1_t vv = __riscv_vle32_v_f32m1(values + i, vl);

        vbool32_t m_low = __riscv_vmflt_vf_f32m1_b32(vv, half_mean, vl);
        vbool32_t m_zero = __riscv_vmand_mm_b32(m_active, m_low, vl);
        if (__riscv_vfirst_m_b32(m_zero, vl) >= 0) {
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1_m(m_zero, values + i, vz, vl);
            vint32m1_t vzi = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1_m(m_zero, (int32_t *)(mask + i), vzi, vl);
        }

        i += (int)vl;
    }

    vcount_acc = __riscv_vmv_v_x_u32m1(0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vl);
        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
        vcount_acc = __riscv_vadd_vx_u32m1_m(m_active, vcount_acc, 1u, vl);
        i += (int)vl;
    }
    __riscv_vsetvl_e32m1(vlmax);
    active = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vcount_acc, vzero_u32, vlmax));

    return active;
}
