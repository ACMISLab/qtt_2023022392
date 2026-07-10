/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3023
 * Dataset record id: teacher::codenet_7028c2dbf56a1853_variant_a::grounded_direct_v1
 * sample_id: codenet_7028c2dbf56a1853_variant_a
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
int suppress_harmonic_bins(const float *spectrum, int bins, int stride, float strong_threshold, unsigned char *suppressed, float *residual_energy) {
    if (spectrum == 0 || suppressed == 0 || residual_energy == 0 || bins <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < bins; ++i) {
        suppressed[i] = 0;
    }

    for (int base = 1; base < bins; ++base) {
        float base_val = spectrum[base * stride];
        if (base_val >= strong_threshold && suppressed[base] == 0) {
            for (int harmonic = base + base; harmonic < bins; harmonic += base) {
                float hv = spectrum[harmonic * stride];
                if (hv <= base_val * 0.65f) {
                    suppressed[harmonic] = 1;
                }
            }
        }
    }

    float energy = 0.0f;
    int kept = 0;
    for (int i = 0; i < bins; ++i) {
        if (suppressed[i] == 0) {
            energy += spectrum[i * stride];
            ++kept;
        }
    }

    *residual_energy = energy;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_harmonic_bins(const float *spectrum, int bins, int stride, float strong_threshold, unsigned char *suppressed, float *residual_energy)
{
    if (spectrum == 0 || suppressed == 0 || residual_energy == 0 || bins <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < bins; ++i) {
        suppressed[i] = 0;
    }

    for (int base = 1; base < bins; ++base) {
        float base_val = spectrum[base * stride];
        if (base_val >= strong_threshold && suppressed[base] == 0) {
            float cutoff = base_val * 0.65f;
            for (int harmonic = base + base; harmonic < bins; harmonic += base) {
                float hv = spectrum[harmonic * stride];
                if (hv <= cutoff) {
                    suppressed[harmonic] = 1;
                }
            }
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)bins);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int i = 0;
    const float *sp = spectrum;
    const uint8_t *sup = (const uint8_t *)suppressed;
    while (i < bins) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bins - i));
        vfloat32m1_t v = __riscv_vlse32_v_f32m1(sp, byte_stride, vl);

        vuint8mf4_t vsup8 = __riscv_vle8_v_u8mf4(sup, vl);
        vuint32m1_t vsup = __riscv_vzext_vf4_u32m1(vsup8, vl);
        vbool32_t m_keep = __riscv_vmseq_vx_u32m1_b32(vsup, 0u, vl);

        vacc = __riscv_vfadd_vv_f32m1_m(m_keep, vacc, v, vl);
        vcnt = __riscv_vadd_vx_u32m1_m(m_keep, vcnt, 1u, vl);

        sp += (ptrdiff_t)vl * (ptrdiff_t)stride;
        sup += vl;
        i += (int)vl;
    }

    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero_f, vlmax);
    float energy = __riscv_vfmv_f_s_f32m1_f32(vsum);

    vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vkept = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero_u, vlmax);
    int kept = (int)__riscv_vmv_x_s_u32m1_u32(vkept);

    *residual_energy = energy;
    return kept;
}
