/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4076
 * Dataset record id: teacher::codenet_9d0d162532887f01_variant_a::grounded_direct_v1
 * sample_id: codenet_9d0d162532887f01_variant_a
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
double prune_stride_candidates(const float *values, int n, int stride, unsigned char *active)
{
    if (n <= 0 || stride <= 0) {
        return 0.0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1u;
    }
    if (n > 0) {
        active[0] = 0u;
    }
    if (n > 1) {
        active[1] = 0u;
    }

    for (int i = 2; i * i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        float pivot = values[i * stride];
        for (int j = i * i; j < n; j += i) {
            float v = values[j * stride];
            if (v <= pivot || ((j - i) % 4 == 0)) {
                active[j] = 0u;
            }
        }
    }

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float v = values[i * stride];
        if (active[i]) {
            sum += (double)v;
        } else {
            sum += (double)v * 0.125;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prune_stride_candidates(const float *values, int n, int stride, unsigned char *active)
{
    if (n <= 0 || stride <= 0) {
        return 0.0;
    }

    int k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - k));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((unsigned char *)(active + k), vone, vl);
        k += (int)vl;
    }
    if (n > 0) {
        active[0] = 0u;
    }
    if (n > 1) {
        active[1] = 0u;
    }

    for (int i = 2; i * i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        float pivot = values[i * stride];
        for (int j = i * i; j < n; j += i) {
            float v = values[j * stride];
            if (v <= pivot || ((j - i) % 4 == 0)) {
                active[j] = 0u;
            }
        }
    }

    double sum = 0.0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    const float *base = values;
    const unsigned char *abase = active;
    ptrdiff_t base_step = (ptrdiff_t)vlmax * (ptrdiff_t)stride;

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vfloat32m1_t v_vals = __riscv_vlse32_v_f32m1(base, byte_stride, vlmax);
        vuint8mf4_t v_act = __riscv_vle8_v_u8mf4((const unsigned char *)abase, vlmax);
        vbool32_t m_act = __riscv_vmsne_vx_u8mf4_b32(v_act, 0, vlmax);

        vfloat64m2_t v_f64 = __riscv_vfwcvt_f_f_v_f64m2(v_vals, vlmax);
        vfloat64m2_t v_scaled = __riscv_vfmul_vf_f64m2(v_f64, 0.125, vlmax);
        vfloat64m2_t v_sel = __riscv_vmerge_vvm_f64m2(v_scaled, v_f64, m_act, vlmax);
        vacc = __riscv_vfadd_vv_f64m2(vacc, v_sel, vlmax);

        base += base_step;
        abase += vlmax;
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t v_vals = __riscv_vlse32_v_f32m1(base, byte_stride, vl);
        vuint8mf4_t v_act = __riscv_vle8_v_u8mf4((const unsigned char *)abase, vl);
        vbool32_t m_act = __riscv_vmsne_vx_u8mf4_b32(v_act, 0, vl);

        vfloat64m2_t v_f64 = __riscv_vfwcvt_f_f_v_f64m2(v_vals, vl);
        vfloat64m2_t v_scaled = __riscv_vfmul_vf_f64m2(v_f64, 0.125, vl);
        vfloat64m2_t v_sel = __riscv_vmerge_vvm_f64m2(v_scaled, v_f64, m_act, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, v_sel, vl);
    }

    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, v0, vlmax);
    sum = __riscv_vfmv_f_s_f64m1_f64(vres);

    return sum;
}
