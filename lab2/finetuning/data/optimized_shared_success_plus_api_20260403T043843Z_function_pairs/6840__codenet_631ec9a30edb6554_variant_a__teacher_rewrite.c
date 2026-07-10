/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6840
 * Dataset record id: teacher::codenet_631ec9a30edb6554_variant_a::grounded_direct_v1
 * sample_id: codenet_631ec9a30edb6554_variant_a
 * split: val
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
double accumulate_strided_product_with_clip(const double *a, const double *b, double *prefix_sum, int n, int stride_a, int stride_b, double clip)
{
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        int ia = i * stride_a;
        int ib = i * stride_b;
        double v = (*(a + ia)) * (*(b + ib));

        if (v > clip) {
            v = clip + 0.5 * (v - clip);
        } else if (v < -clip) {
            v = -clip + 0.5 * (v + clip);
        } else {
            v = v * 1.1;
        }

        total += v;
        prefix_sum[i] = total;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_strided_product_with_clip(const double *a, const double *b, double *prefix_sum, int n, int stride_a, int stride_b, double clip)
{
    double total = 0.0;
    if (n <= 0) {
        return total;
    }

    const double neg_clip = -clip;
    const double half_clip = 0.5 * clip;
    const double half = 0.5;
    const double scale = 1.1;
    const ptrdiff_t stride_a_bytes = (ptrdiff_t)stride_a * (ptrdiff_t)sizeof(double);
    const ptrdiff_t stride_b_bytes = (ptrdiff_t)stride_b * (ptrdiff_t)sizeof(double);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        const double *pa = a + (ptrdiff_t)i * (ptrdiff_t)stride_a;
        const double *pb = b + (ptrdiff_t)i * (ptrdiff_t)stride_b;

        vfloat64m1_t va = (stride_a == 1) ? __riscv_vle64_v_f64m1(a + i, vl)
                                          : __riscv_vlse64_v_f64m1(pa, stride_a_bytes, vl);
        vfloat64m1_t vb = (stride_b == 1) ? __riscv_vle64_v_f64m1(b + i, vl)
                                          : __riscv_vlse64_v_f64m1(pb, stride_b_bytes, vl);

        vfloat64m1_t vp = __riscv_vfmul_vv_f64m1(va, vb, vl);

        vbool64_t m_gt = __riscv_vmfgt_vf_f64m1_b64(vp, clip, vl);
        vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(vp, neg_clip, vl);

        vfloat64m1_t vhalf = __riscv_vfmul_vf_f64m1(vp, half, vl);
        vfloat64m1_t v_else = __riscv_vfmul_vf_f64m1(vp, scale, vl);
        vfloat64m1_t v_gt = __riscv_vfadd_vf_f64m1(vhalf, half_clip, vl);
        vfloat64m1_t v_lt = __riscv_vfsub_vf_f64m1(vhalf, half_clip, vl);

        vfloat64m1_t v_tmp = __riscv_vmerge_vvm_f64m1(v_else, v_gt, m_gt, vl);
        vfloat64m1_t v_val = __riscv_vmerge_vvm_f64m1(v_tmp, v_lt, m_lt, vl);

        vfloat64m1_t v_scan = v_val;
        vfloat64m1_t v_zero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat64m1_t v_shift = __riscv_vslideup_vx_f64m1(v_zero, v_scan, off, vl);
            v_scan = __riscv_vfadd_vv_f64m1(v_scan, v_shift, vl);
        }

        vfloat64m1_t v_carry = __riscv_vfmv_v_f_f64m1(total, vl);
        v_scan = __riscv_vfadd_vv_f64m1(v_scan, v_carry, vl);
        __riscv_vse64_v_f64m1(prefix_sum + i, v_scan, vl);

        vfloat64m1_t v_last = __riscv_vslidedown_vx_f64m1(v_scan, vl - 1, vl);
        total = __riscv_vfmv_f_s_f64m1_f64(v_last);

        i += (int)vl;
    }

    return total;
}
