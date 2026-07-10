/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2626
 * Dataset record id: teacher::codenet_5fbe58521bf3cce7_variant_a::grounded_direct_v1
 * sample_id: codenet_5fbe58521bf3cce7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
double scan_strided_penalty(const double *a, int n, int start, int back_steps, int forward_steps, int stride, double cap)
{
    double over = 0.0;
    int idx = start;
    int t = back_steps;
    int u = 0;

    if (n <= 0 || stride <= 0) {
        return 0.0;
    }

    while (t > 0) {
        idx -= stride;
        t--;
    }

    while (u < forward_steps) {
        idx++;
        u++;
    }

    int i = 0;
    while (i < n) {
        int p = idx + i * stride;
        if (p < 0) {
            double d = (double)(-p);
            over += 0.5 * d * d;
        } else if (p >= n) {
            double d = (double)(p - (n - 1));
            over += 0.5 * d * d;
        } else {
            double v = *(a + p);
            if (v > cap) {
                over += v - cap;
            } else if (v < -cap) {
                over += (-cap - v) * 0.5;
            } else {
                over += v * 0.05;
            }
        }
        i++;
    }

    return over;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double scan_strided_penalty(const double *a, int n, int start, int back_steps, int forward_steps, int stride, double cap)
{
    double over = 0.0;
    int idx = start;
    int t = back_steps;
    int u = 0;

    if (n <= 0 || stride <= 0) {
        return 0.0;
    }

    while (t > 0) {
        idx -= stride;
        t--;
    }

    while (u < forward_steps) {
        idx++;
        u++;
    }

    long long idx_ll = (long long)idx;
    int mid_start = 0;
    int mid_end = n;

    if (idx_ll < 0) {
        long long need = -idx_ll;
        mid_start = (int)((need + (long long)stride - 1) / (long long)stride);
        if (mid_start > n) mid_start = n;
    }

    if (idx_ll > (long long)(n - 1)) {
        mid_end = 0;
    } else {
        long long diff = (long long)(n - 1) - idx_ll;
        long long max_i = diff / (long long)stride;
        long long end_ll = max_i + 1;
        if (end_ll < 0) end_ll = 0;
        if (end_ll > (long long)n) end_ll = (long long)n;
        mid_end = (int)end_ll;
    }

    if (mid_start > mid_end) {
        mid_start = mid_end;
    }

    for (int i = 0; i < mid_start; ++i) {
        long long p = idx_ll + (long long)i * (long long)stride;
        double d = (double)(-p);
        over += 0.5 * d * d;
    }

    if (mid_start < mid_end) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
        const double neg_cap = -cap;
        const int len = mid_end - mid_start;
        const size_t vlmax = __riscv_vsetvl_e64m1((size_t)len);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int i = mid_start;
        while (i < mid_end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(mid_end - i));
            long long p0 = idx_ll + (long long)i * (long long)stride;
            const double *base = a + p0;
            vfloat64m1_t vv = __riscv_vlse64_v_f64m1(base, byte_stride, vl);

            vfloat64m1_t v_mid = __riscv_vfmul_vf_f64m1(vv, 0.05, vl);
            vbool64_t m_gt = __riscv_vmfgt_vf_f64m1_b64(vv, cap, vl);
            vfloat64m1_t v_gt = __riscv_vfsub_vf_f64m1(vv, cap, vl);
            vfloat64m1_t contrib = __riscv_vmerge_vvm_f64m1(v_mid, v_gt, m_gt, vl);

            vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(vv, neg_cap, vl);
            vfloat64m1_t v_lt = __riscv_vfrsub_vf_f64m1(vv, neg_cap, vl);
            v_lt = __riscv_vfmul_vf_f64m1(v_lt, 0.5, vl);
            contrib = __riscv_vmerge_vvm_f64m1(contrib, v_lt, m_lt, vl);

            vacc = __riscv_vfadd_vv_f64m1(vacc, contrib, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        over += __riscv_vfmv_f_s_f64m1_f64(vsum);
    }

    for (int i = mid_end; i < n; ++i) {
        long long p = idx_ll + (long long)i * (long long)stride;
        double d = (double)(p - (long long)(n - 1));
        over += 0.5 * d * d;
    }

    return over;
}
