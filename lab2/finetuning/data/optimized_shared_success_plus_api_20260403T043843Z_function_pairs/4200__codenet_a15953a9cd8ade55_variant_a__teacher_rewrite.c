/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4200
 * Dataset record id: teacher::codenet_a15953a9cd8ade55_variant_a::grounded_direct_v1
 * sample_id: codenet_a15953a9cd8ade55_variant_a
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
void build_augmented_with_row_reduce(const double *a, const double *b, double *aug, double *row_reduce, int n, int a_stride, int aug_stride, double min_odd_value) {
    for (int i = 0; i < n; ++i) {
        const double *src = a + i * a_stride;
        double *dst = aug + i * aug_stride;
        double sum = 0.0;

        for (int j = 0; j < n; ++j) {
            double v = src[j];
            if ((j & 1) && v < min_odd_value) {
                v = min_odd_value;
            }
            dst[j] = v;
            sum += v;
        }

        dst[n] = b[i];
        row_reduce[i] = sum + b[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_augmented_with_row_reduce(const double *a, const double *b, double *aug, double *row_reduce, int n, int a_stride, int aug_stride, double min_odd_value)
{
    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    for (int i = 0; i < n; ++i) {
        const double *src = a + (int64_t)i * a_stride;
        double *dst = aug + (int64_t)i * aug_stride;
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int j = 0;
        while (j < n) {
            const size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(src + j, vl);

            const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            const vuint64m1_t vcol = __riscv_vadd_vx_u64m1(vid, (uint64_t)j, vl);
            const vuint64m1_t vlsb = __riscv_vand_vx_u64m1(vcol, 1u, vl);
            const vbool64_t modd = __riscv_vmsne_vx_u64m1_b64(vlsb, 0u, vl);

            const vbool64_t m_lt = __riscv_vmflt_vf_f64m1_b64(v, min_odd_value, vl);
            const vbool64_t m_rep = __riscv_vmand_mm_b64(modd, m_lt, vl);
            v = __riscv_vfmerge_vfm_f64m1(v, min_odd_value, m_rep, vl);

            __riscv_vse64_v_f64m1(dst + j, v, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
            j += (int)vl;
        }

        dst[n] = b[i];
        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        const vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        double sum = 0.0;
        __riscv_vse64_v_f64m1(&sum, vred, 1);
        row_reduce[i] = sum + b[i];
    }
}
