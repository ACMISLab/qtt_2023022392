/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2094
 * Dataset record id: teacher::codenet_4b707335117a9a11_variant_a::grounded_direct_v1
 * sample_id: codenet_4b707335117a9a11_variant_a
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
float rebalance_stride_segments(float *data, int n, int stride, float gate)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int pivot = 0;
    float max_abs = data[0] >= 0.0f ? data[0] : -data[0];

    for (int i = stride; i < n; i += stride) {
        float v = data[i];
        float av = v >= 0.0f ? v : -v;
        if (av > max_abs || (av == max_abs && v > data[pivot])) {
            max_abs = av;
            pivot = i;
        }
    }

    for (int i = pivot; i >= stride; i -= stride) {
        float t = data[i];
        data[i] = data[i - stride];
        data[i - stride] = t;
    }

    float pivot_val = data[0];
    float sum = 0.0f;

    for (int i = 0; i < n; ++i) {
        float v = data[i];
        if ((i % stride) == 0) {
            v = v - 0.3f * pivot_val;
        } else if (v < gate) {
            v = v + (gate - v) * 0.5f;
        } else {
            v = v - 0.05f * gate;
        }
        data[i] = v;
        sum += (i & 1) ? -v : v;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float rebalance_stride_segments(float *data, int n, int stride, float gate)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    int pivot = 0;
    float max_abs = data[0] >= 0.0f ? data[0] : -data[0];

    for (int i = stride; i < n; i += stride) {
        float v = data[i];
        float av = v >= 0.0f ? v : -v;
        if (av > max_abs || (av == max_abs && v > data[pivot])) {
            max_abs = av;
            pivot = i;
        }
    }

    for (int i = pivot; i >= stride; i -= stride) {
        float t = data[i];
        data[i] = data[i - stride];
        data[i - stride] = t;
    }

    float pivot_val = data[0];
    float sum = 0.0f;

    float bias = -0.3f * pivot_val;
    float gate_half = 0.5f * gate;
    float gate_dec = 0.05f * gate;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t v = __riscv_vle32_v_f32m1(data + i, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t rem = __riscv_vremu_vx_u32m1(idx, (uint32_t)stride, vl);

        vbool32_t m_seg0 = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl);
        vbool32_t m_not_seg0 = __riscv_vmnot_m_b32(m_seg0, vl);

        v = __riscv_vfadd_vf_f32m1_m(m_seg0, v, bias, vl);

        vbool32_t m_lt_gate = __riscv_vmflt_vf_f32m1_b32(v, gate, vl);
        vbool32_t m_lt = __riscv_vmand_mm_b32(m_not_seg0, m_lt_gate, vl);
        vbool32_t m_ge = __riscv_vmand_mm_b32(m_not_seg0, __riscv_vmnot_m_b32(m_lt_gate, vl), vl);

        vfloat32m1_t v_half = __riscv_vfmul_vf_f32m1(v, 0.5f, vl);
        vfloat32m1_t v_lt = __riscv_vfadd_vf_f32m1(v_half, gate_half, vl);
        vfloat32m1_t v_lt_diff = __riscv_vfsub_vv_f32m1(v_lt, v, vl);
        v = __riscv_vfadd_vv_f32m1_m(m_lt, v, v_lt_diff, vl);

        v = __riscv_vfsub_vf_f32m1_m(m_ge, v, gate_dec, vl);

        __riscv_vse32_v_f32m1(data + i, v, vl);

        vuint32m1_t idx1 = __riscv_vand_vx_u32m1(idx, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(idx1, 0, vl);
        vbool32_t m_even = __riscv_vmnot_m_b32(m_odd, vl);
        vacc = __riscv_vfadd_vv_f32m1_m(m_even, vacc, v, vl);
        vacc = __riscv_vfsub_vv_f32m1_m(m_odd, vacc, v, vl);

        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    float out[1];
    __riscv_vse32_v_f32m1(out, red, 1);
    sum = out[0];
    return sum;
}
