/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4924
 * Dataset record id: teacher::codenet_c09c210febe43d85_variant_a::grounded_direct_v1
 * sample_id: codenet_c09c210febe43d85_variant_a
 * split: train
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
double fission_seed_stride_reduce(double *arr, const double *bias, int n, int stride, double low, double high, unsigned int seed)
{
    if (arr == 0 || n <= 0 || stride <= 0) return 0.0;

    if (high < low) {
        double t = low;
        low = high;
        high = t;
    }

    unsigned int s = seed ? seed : 1u;
    double sum = 0.0;

    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        double r = (double)(s & 0x00FFFFFFu) / 16777215.0;
        double v = low + (high - low) * r;

        if (bias != 0) {
            double b = *(bias + i * stride);
            if (b > v) {
                v = 0.7 * b + 0.3 * v;
            } else {
                v = 0.4 * b + 0.6 * v;
            }
        }

        *(arr + i * stride) = v;

        if ((i % 3) == 0) {
            sum += v;
        } else if (v > 0.0) {
            sum += 0.5 * v;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double fission_seed_stride_reduce(double *arr, const double *bias, int n, int stride, double low, double high, unsigned int seed)
{
    if (arr == 0 || n <= 0 || stride <= 0) return 0.0;

    if (high < low) {
        double t = low;
        low = high;
        high = t;
    }

    unsigned int s = seed ? seed : 1u;
    double range = high - low;
    long byte_stride = (long)stride * (long)sizeof(double);
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        double vbuf[vl];

        for (size_t k = 0; k < vl; ++k) {
            s = s * 1664525u + 1013904223u;
            double r = (double)(s & 0x00FFFFFFu) / 16777215.0;
            vbuf[k] = low + range * r;
        }

        vfloat64m1_t vv = __riscv_vle64_v_f64m1(vbuf, vl);

        if (bias != 0) {
            vfloat64m1_t vb = __riscv_vlse64_v_f64m1(bias + (long)i * stride, byte_stride, vl);

            vfloat64m1_t hi = __riscv_vfadd_vv_f64m1(
                __riscv_vfmul_vf_f64m1(vb, 0.7, vl),
                __riscv_vfmul_vf_f64m1(vv, 0.3, vl),
                vl);

            vfloat64m1_t lo = __riscv_vfadd_vv_f64m1(
                __riscv_vfmul_vf_f64m1(vb, 0.4, vl),
                __riscv_vfmul_vf_f64m1(vv, 0.6, vl),
                vl);

            vbool64_t m = __riscv_vmfgt_vv_f64m1_b64(vb, vv, vl);
            vv = __riscv_vmerge_vvm_f64m1(lo, hi, m, vl);
        }

        __riscv_vsse64_v_f64m1(arr + (long)i * stride, byte_stride, vv, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vidx = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);
        vuint64m1_t vmod = __riscv_vremu_vx_u64m1(vidx, 3u, vl);

        vbool64_t m_mod0 = __riscv_vmseq_vx_u64m1_b64(vmod, 0u, vl);
        vbool64_t m_pos = __riscv_vmfgt_vf_f64m1_b64(vv, 0.0, vl);
        vbool64_t m_not_mod0 = __riscv_vmnot_m_b64(m_mod0, vl);
        vbool64_t m_else = __riscv_vmand_mm_b64(m_pos, m_not_mod0, vl);

        vfloat64m1_t vcontrib = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vcontrib = __riscv_vmerge_vvm_f64m1(vcontrib, vv, m_mod0, vl);

        vfloat64m1_t vhalf = __riscv_vfmul_vf_f64m1(vv, 0.5, vl);
        vcontrib = __riscv_vmerge_vvm_f64m1(vcontrib, vhalf, m_else, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vinit, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
