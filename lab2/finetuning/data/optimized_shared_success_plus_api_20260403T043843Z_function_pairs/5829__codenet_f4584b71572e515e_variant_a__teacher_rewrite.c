/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5829
 * Dataset record id: teacher::codenet_f4584b71572e515e_variant_a::grounded_direct_v1
 * sample_id: codenet_f4584b71572e515e_variant_a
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
float centered_stride_update_energy(const float *a, const float *b, float *state, int n, int stride, float gain) {
    if (n <= 0 || stride <= 0) {
        return 0.0f;
    }

    float mean_delta = 0.0f;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        mean_delta += a[idx] - b[idx];
    }
    mean_delta /= (float)n;

    float energy = 0.0f;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        float centered = (a[idx] - b[idx]) - mean_delta;
        float updated = state[idx];

        if (centered > 0.0f) {
            updated += gain * centered;
        } else {
            updated += 0.5f * gain * centered;
        }

        state[idx] = updated;
        energy += updated * updated;
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float centered_stride_update_energy(const float *a, const float *b, float *state, int n, int stride, float gain)
{
    if (n <= 0 || stride <= 0) {
        return 0.0f;
    }

    const float half_gain = 0.5f * gain;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int idx = i * stride;

        vfloat32m1_t va = __riscv_vlse32_v_f32m1(a + idx, byte_stride, vl);
        vfloat32m1_t vb = __riscv_vlse32_v_f32m1(b + idx, byte_stride, vl);
        vfloat32m1_t vdelta = __riscv_vfsub_vv_f32m1(va, vb, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vdelta, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vmean = __riscv_vfredusum_vs_f32m1_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    float mean_delta = __riscv_vfmv_f_s_f32m1_f32(vmean) / (float)n;

    vfloat32m1_t venergy = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int idx = i * stride;

        vfloat32m1_t va = __riscv_vlse32_v_f32m1(a + idx, byte_stride, vl);
        vfloat32m1_t vb = __riscv_vlse32_v_f32m1(b + idx, byte_stride, vl);
        vfloat32m1_t vs = __riscv_vlse32_v_f32m1(state + idx, byte_stride, vl);

        vfloat32m1_t vdelta = __riscv_vfsub_vv_f32m1(va, vb, vl);
        vfloat32m1_t vcentered = __riscv_vfsub_vf_f32m1(vdelta, mean_delta, vl);
        vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vcentered, half_gain, vl);
        vfloat32m1_t vupdated = __riscv_vfadd_vv_f32m1(vs, vscaled, vl);

        vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(vcentered, 0.0f, vl);
        vupdated = __riscv_vfadd_vv_f32m1_m(mpos, vupdated, vscaled, vl);

        __riscv_vsse32_v_f32m1(state + idx, byte_stride, vupdated, vl);
        venergy = __riscv_vfmacc_vv_f32m1(venergy, vupdated, vupdated, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vres = __riscv_vfredusum_vs_f32m1_f32m1(venergy, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}
