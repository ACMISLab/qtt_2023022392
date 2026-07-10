/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0316
 * Dataset record id: teacher::codenet_020e673d488286db_variant_a::grounded_direct_v1
 * sample_id: codenet_020e673d488286db_variant_a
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
void assemble_conditioned_augmented(const double *a, const double *b, double *aug, int n, int lda) {
    if (a == 0 || b == 0 || aug == 0 || n <= 0 || lda < n) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        const double *src = a + i * lda;
        double *dst = aug + i * (n + 1);
        double even_sum = 0.0;
        double odd_sum = 0.0;

        for (int j = 0; j < n; j += 2) {
            double v = src[j];
            dst[j] = v;
            even_sum += v;
        }

        for (int j = 1; j < n; j += 2) {
            double v = src[j];
            if (v < 0.0) {
                v = 0.0;
            }
            dst[j] = v;
            odd_sum += v;
        }

        double tail = b[i] - (even_sum - 0.5 * odd_sum);
        if (tail < 0.0) {
            tail = 0.0;
        }
        dst[n] = tail;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void assemble_conditioned_augmented(const double *a, const double *b, double *aug, int n, int lda)
{
    if (a == 0 || b == 0 || aug == 0 || n <= 0 || lda < n) {
        return;
    }

    const long stride_bytes = (long)(2 * (int)sizeof(double));

    for (int i = 0; i < n; ++i) {
        const double *src = a + i * lda;
        double *dst = aug + i * (n + 1);
        double even_sum = 0.0;
        double odd_sum = 0.0;

        int even_count = (n + 1) >> 1;
        for (int p = 0; p < even_count; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(even_count - p));
            const double *src_even = src + (p << 1);
            double *dst_even = dst + (p << 1);
            vfloat64m1_t ve = __riscv_vlse64_v_f64m1(src_even, stride_bytes, vl);
            __riscv_vsse64_v_f64m1(dst_even, stride_bytes, ve, vl);
            vfloat64m1_t v_init = __riscv_vfmv_v_f_f64m1(even_sum, vl);
            vfloat64m1_t v_sum = __riscv_vfredosum_vs_f64m1_f64m1(ve, v_init, vl);
            even_sum = __riscv_vfmv_f_s_f64m1_f64(v_sum);

            p += (int)vl;
        }

        int odd_count = n >> 1;
        for (int p = 0; p < odd_count; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(odd_count - p));
            const double *src_odd = src + ((p << 1) + 1);
            double *dst_odd = dst + ((p << 1) + 1);
            vfloat64m1_t vo = __riscv_vlse64_v_f64m1(src_odd, stride_bytes, vl);
            vbool64_t neg = __riscv_vmflt_vf_f64m1_b64(vo, 0.0, vl);
            vo = __riscv_vfmerge_vfm_f64m1(vo, 0.0, neg, vl);
            __riscv_vsse64_v_f64m1(dst_odd, stride_bytes, vo, vl);
            vfloat64m1_t v_init = __riscv_vfmv_v_f_f64m1(odd_sum, vl);
            vfloat64m1_t v_sum = __riscv_vfredosum_vs_f64m1_f64m1(vo, v_init, vl);
            odd_sum = __riscv_vfmv_f_s_f64m1_f64(v_sum);

            p += (int)vl;
        }

        double tail = b[i] - (even_sum - 0.5 * odd_sum);
        if (tail < 0.0) {
            tail = 0.0;
        }
        dst[n] = tail;
    }
}
