/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7279
 * Dataset record id: teacher::codenet_6d91ee92a841d3e0_variant_a::grounded_direct_v1
 * sample_id: codenet_6d91ee92a841d3e0_variant_a
 * split: test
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
double build_augmented_strided(const double *a, const double *b, double *aug, int n, int lda, int ldaug, double cap) {
    double checksum = 0.0;
    for (int i = 0; i < n; ++i) {
        int src_row = i * lda;
        int dst_row = i * ldaug;
        double row_sum = 0.0;

        for (int j = 0; j < n; ++j) {
            double v = a[src_row + j];
            if (v > cap) {
                v = cap;
            } else if (v < -cap) {
                v = -cap;
            }
            aug[dst_row + j] = v;
            row_sum += v;
        }

        double rhs = b[i];
        if (row_sum > 0.0) {
            rhs -= 0.01 * row_sum;
        } else {
            rhs += 0.01 * row_sum;
        }
        aug[dst_row + n] = rhs;
        checksum += rhs;
    }
    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double build_augmented_strided(const double *a, const double *b, double *aug, int n, int lda, int ldaug, double cap)
{
    double checksum = 0.0;
    const double neg_cap = -cap;

    for (int i = 0; i < n; ++i) {
        const double *src = a + (int64_t)i * (int64_t)lda;
        double *dst = aug + (int64_t)i * (int64_t)ldaug;
        const size_t vlmax = __riscv_vsetvlmax_e64m1();
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t vv = __riscv_vle64_v_f64m1(src + j, vl);
            vv = __riscv_vfmin_vf_f64m1(vv, cap, vl);
            vv = __riscv_vfmax_vf_f64m1(vv, neg_cap, vl);
            __riscv_vse64_v_f64m1(dst + j, vv, vl);

            vacc = __riscv_vfadd_vv_f64m1(vacc, vv, vl);

            j += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double row_sum = __riscv_vfmv_f_s_f64m1_f64(vsum);

        double rhs = b[i];
        if (row_sum > 0.0) {
            rhs -= 0.01 * row_sum;
        } else {
            rhs += 0.01 * row_sum;
        }
        dst[n] = rhs;
        checksum += rhs;
    }

    return checksum;
}
