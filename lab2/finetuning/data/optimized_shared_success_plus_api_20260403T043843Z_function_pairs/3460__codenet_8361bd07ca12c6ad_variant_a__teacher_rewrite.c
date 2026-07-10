/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3460
 * Dataset record id: teacher::codenet_8361bd07ca12c6ad_variant_a::grounded_direct_v1
 * sample_id: codenet_8361bd07ca12c6ad_variant_a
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
float update_strided_masked_state(const unsigned char *b, const float *input, float *state, int n, int stride, float scale) {
    if (!b || !input || !state || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int suffix_begin = 0;
    for (int pos = n - 1; pos >= 0; --pos) {
        if (b[pos] == 0u) {
            suffix_begin = pos + 1;
            break;
        }
    }

    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        float candidate = input[idx];

        if (i >= suffix_begin && b[i] != 0u) {
            candidate *= scale;
        } else if (b[i] == 0u) {
            candidate = 0.0f;
        }

        if (candidate > state[idx]) {
            state[idx] += (candidate - state[idx]) * 0.75f;
        } else {
            state[idx] += (candidate - state[idx]) * 0.25f;
        }

        total += state[idx];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_strided_masked_state(const unsigned char *b, const float *input, float *state, int n,
                                  int stride, float scale)
{
    if (!b || !input || !state || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int suffix_begin = 0;
    for (int pos = n - 1; pos >= 0; --pos) {
        if (b[pos] == 0u) {
            suffix_begin = pos + 1;
            break;
        }
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    float tail_total = 0.0f;

    const int step = (int)vlmax;

    int i = 0;
    while (i + step <= suffix_begin) {
        ptrdiff_t base_off = (ptrdiff_t)i * (ptrdiff_t)stride;

        vfloat32m1_t vin = __riscv_vlse32_v_f32m1(input + base_off, byte_stride, vlmax);
        vfloat32m1_t vst = __riscv_vlse32_v_f32m1(state + base_off, byte_stride, vlmax);

        vuint8mf4_t vb = __riscv_vle8_v_u8mf4(b + i, vlmax);
        vbool32_t m_zero = __riscv_vmseq_vx_u8mf4_b32(vb, 0, vlmax);

        vint32m1_t vin_bits = __riscv_vreinterpret_v_f32m1_i32m1(vin);
        vint32m1_t cand_bits = __riscv_vmerge_vxm_i32m1(vin_bits, 0, m_zero, vlmax);
        vfloat32m1_t vcand = __riscv_vreinterpret_v_i32m1_f32m1(cand_bits);

        vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(vcand, vst, vlmax);
        vfloat32m1_t vnew = __riscv_vfmacc_vf_f32m1(vst, 0.25f, diff, vlmax);

        vbool32_t m_le = __riscv_vmfle_vv_f32m1_b32(vcand, vst, vlmax);
        vfloat32m1_t vextra = __riscv_vfmul_vf_f32m1(diff, 0.5f, vlmax);
        vint32m1_t vextra_bits = __riscv_vreinterpret_v_f32m1_i32m1(vextra);
        vextra_bits = __riscv_vmerge_vxm_i32m1(vextra_bits, 0, m_le, vlmax);
        vextra = __riscv_vreinterpret_v_i32m1_f32m1(vextra_bits);
        vnew = __riscv_vfadd_vv_f32m1(vnew, vextra, vlmax);

        __riscv_vsse32_v_f32m1(state + base_off, byte_stride, vnew, vlmax);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vnew, vlmax);

        i += step;
    }

    for (; i < suffix_begin; ++i) {
        int idx = i * stride;
        float candidate = input[idx];

        if (b[i] == 0u) candidate = 0.0f;

        if (candidate > state[idx]) {
            state[idx] += (candidate - state[idx]) * 0.75f;
        } else {
            state[idx] += (candidate - state[idx]) * 0.25f;
        }
        tail_total += state[idx];
    }

    i = suffix_begin;
    while (i + step <= n) {
        ptrdiff_t base_off = (ptrdiff_t)i * (ptrdiff_t)stride;

        vfloat32m1_t vin = __riscv_vlse32_v_f32m1(input + base_off, byte_stride, vlmax);
        vfloat32m1_t vst = __riscv_vlse32_v_f32m1(state + base_off, byte_stride, vlmax);

        vuint8mf4_t vb = __riscv_vle8_v_u8mf4(b + i, vlmax);
        vbool32_t m_zero = __riscv_vmseq_vx_u8mf4_b32(vb, 0, vlmax);

        vfloat32m1_t vin_scaled = __riscv_vfmul_vf_f32m1(vin, scale, vlmax);
        vint32m1_t vin_bits = __riscv_vreinterpret_v_f32m1_i32m1(vin_scaled);
        vint32m1_t cand_bits = __riscv_vmerge_vxm_i32m1(vin_bits, 0, m_zero, vlmax);
        vfloat32m1_t vcand = __riscv_vreinterpret_v_i32m1_f32m1(cand_bits);

        vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(vcand, vst, vlmax);
        vfloat32m1_t vnew = __riscv_vfmacc_vf_f32m1(vst, 0.25f, diff, vlmax);

        vbool32_t m_le = __riscv_vmfle_vv_f32m1_b32(vcand, vst, vlmax);
        vfloat32m1_t vextra = __riscv_vfmul_vf_f32m1(diff, 0.5f, vlmax);
        vint32m1_t vextra_bits = __riscv_vreinterpret_v_f32m1_i32m1(vextra);
        vextra_bits = __riscv_vmerge_vxm_i32m1(vextra_bits, 0, m_le, vlmax);
        vextra = __riscv_vreinterpret_v_i32m1_f32m1(vextra_bits);
        vnew = __riscv_vfadd_vv_f32m1(vnew, vextra, vlmax);

        __riscv_vsse32_v_f32m1(state + base_off, byte_stride, vnew, vlmax);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vnew, vlmax);

        i += step;
    }

    for (; i < n; ++i) {
        int idx = i * stride;
        float candidate = input[idx];

        if (b[i] != 0u) {
            candidate *= scale;
        } else {
            candidate = 0.0f;
        }

        if (candidate > state[idx]) {
            state[idx] += (candidate - state[idx]) * 0.75f;
        } else {
            state[idx] += (candidate - state[idx]) * 0.25f;
        }
        tail_total += state[idx];
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float total = __riscv_vfmv_f_s_f32m1_f32(red) + tail_total;
    return total;
}
