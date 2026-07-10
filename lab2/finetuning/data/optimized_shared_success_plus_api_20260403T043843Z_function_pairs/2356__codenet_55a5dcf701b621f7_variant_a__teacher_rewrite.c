/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2356
 * Dataset record id: teacher::codenet_55a5dcf701b621f7_variant_a::grounded_direct_v1
 * sample_id: codenet_55a5dcf701b621f7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
float update_strided_state(const float *x, const float *gate, float *state, int n, int stride, float leak, float bias)
{
    float energy = 0.0f;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        float xi = x[idx];
        float gi = gate[i];
        float si = state[idx] * leak + xi + bias;

        if (xi > gi) {
            si += (xi - gi) * 0.5f;
        } else {
            si -= (gi - xi) * 0.25f;
        }

        state[idx] = si;
        energy += si * si;
    }
    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_strided_state(const float *x, const float *gate, float *state, int n, int stride, float leak, float bias)
{
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const float *x_ptr = x + (ptrdiff_t)i * stride;
        float *state_ptr = state + (ptrdiff_t)i * stride;

        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x_ptr, byte_stride, vl);
        vfloat32m1_t vg = __riscv_vle32_v_f32m1(gate + i, vl);
        vfloat32m1_t vs = __riscv_vlse32_v_f32m1(state_ptr, byte_stride, vl);

        vs = __riscv_vfmul_vf_f32m1(vs, leak, vl);
        vs = __riscv_vfadd_vv_f32m1(vs, vx, vl);
        vs = __riscv_vfadd_vf_f32m1(vs, bias, vl);

        vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(vx, vg, vl);
        vfloat32m1_t adj = __riscv_vfmul_vf_f32m1(diff, 0.25f, vl);
        vs = __riscv_vfadd_vv_f32m1(vs, adj, vl);

        vbool32_t m_gt = __riscv_vmfgt_vv_f32m1_b32(vx, vg, vl);
        vs = __riscv_vfadd_vv_f32m1_mu(m_gt, vs, vs, adj, vl);

        __riscv_vsse32_v_f32m1(state_ptr, byte_stride, vs, vl);

        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vs, vs, vl);
        vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vsq, vl);

        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}
