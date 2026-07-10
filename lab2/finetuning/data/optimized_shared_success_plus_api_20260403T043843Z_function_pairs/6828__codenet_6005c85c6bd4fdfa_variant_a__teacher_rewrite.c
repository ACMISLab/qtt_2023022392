/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6828
 * Dataset record id: teacher::codenet_6005c85c6bd4fdfa_variant_a::grounded_direct_v1
 * sample_id: codenet_6005c85c6bd4fdfa_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int binomial_stride_reduce(const double *src, double *dst, int n, int order, int stride, double threshold) {
    if (src == 0 || dst == 0 || n <= 0 || order < 0 || stride <= 0) {
        return -1;
    }

    int span = order * stride;
    if (span >= n) {
        return -2;
    }

    for (int i = 0; i < n; ++i) {
        dst[i] = src[i];
    }

    int updated = 0;
    for (int i = 0; i + span < n; ++i) {
        long double coeff = 1.0L;
        long double weighted = 0.0L;
        long double norm = 0.0L;
        const double *base = src + i;

        for (int j = 0; j <= order; ++j) {
            long double sample = (long double)base[j * stride];
            weighted += coeff * sample;
            norm += coeff;

            if (j < order) {
                coeff *= (long double)(order - j);
                coeff /= (long double)(j + 1);
            }
        }

        double value = (double)(weighted / norm);
        if (value >= threshold || value <= -threshold) {
            dst[i] = value;
            ++updated;
        } else {
            dst[i] = 0.5 * value;
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int binomial_stride_reduce(const double *src, double *dst, int n, int order, int stride, double threshold)
{
    if (src == 0 || dst == 0 || n <= 0 || order < 0 || stride <= 0) {
        return -1;
    }

    int span = order * stride;
    if (span >= n) {
        return -2;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vsrc = __riscv_vle64_v_f64m1(src + i, vl);
        __riscv_vse64_v_f64m1(dst + i, vsrc, vl);
        i += (int)vl;
    }

    int limit = n - span;

    double coeffs[order + 1];
    long double coeff_ld = 1.0L;
    long double norm_ld = 0.0L;
    for (int j = 0; j <= order; ++j) {
        coeffs[j] = (double)coeff_ld;
        norm_ld += coeff_ld;
        if (j < order) {
            coeff_ld *= (long double)(order - j);
            coeff_ld /= (long double)(j + 1);
        }
    }

    const double norm = (double)norm_ld;
    const double neg_threshold = -threshold;
    const int all_updated = (threshold < 0.0);

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)limit);
    vuint64m1_t vcount = __riscv_vmv_v_x_u64m1(0, vlmax);
    const vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
    const vuint64m1_t vone = __riscv_vmv_v_x_u64m1(1, vlmax);

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));
        vfloat64m1_t vweighted = __riscv_vfmv_v_f_f64m1(0.0, vl);

        for (int j = 0; j <= order; ++j) {
            const double *p = src + i + j * stride;
            vfloat64m1_t vs = __riscv_vle64_v_f64m1(p, vl);
            vfloat64m1_t vterm = __riscv_vfmul_vf_f64m1(vs, coeffs[j], vl);
            vweighted = __riscv_vfadd_vv_f64m1(vweighted, vterm, vl);
        }

        vfloat64m1_t vvalue = __riscv_vfdiv_vf_f64m1(vweighted, norm, vl);

        vbool64_t m;
        if (all_updated) {
            m = __riscv_vmsne_vx_u64m1_b64(vone, 0, vl);
        } else {
            vbool64_t m_ge = __riscv_vmfge_vf_f64m1_b64(vvalue, threshold, vl);
            vbool64_t m_le = __riscv_vmfle_vf_f64m1_b64(vvalue, neg_threshold, vl);
            m = __riscv_vmor_mm_b64(m_ge, m_le, vl);
        }

        vfloat64m1_t vhalf = __riscv_vfmul_vf_f64m1(vvalue, 0.5, vl);
        __riscv_vse64_v_f64m1(dst + i, vhalf, vl);
        __riscv_vse64_v_f64m1_m(m, dst + i, vvalue, vl);

        vuint64m1_t vincr = __riscv_vmerge_vvm_u64m1(vzero, vone, m, vl);
        vcount = __riscv_vadd_vv_u64m1(vcount, vincr, vl);

        i += (int)vl;
    }

    vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vcount, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u64m1_u64(vred);
}
