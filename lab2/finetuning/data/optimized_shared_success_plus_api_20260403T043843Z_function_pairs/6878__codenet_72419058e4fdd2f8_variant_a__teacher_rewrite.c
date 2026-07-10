/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6878
 * Dataset record id: teacher::codenet_72419058e4fdd2f8_variant_a::grounded_direct_v1
 * sample_id: codenet_72419058e4fdd2f8_variant_a
 * split: val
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
float fit_epoch_strided(float *weights, int dim, const float *samples, const float *targets, int n, int stride, float lr, float update_threshold)
{
    float avg_abs_error = 0.0f;
    if (!weights || !samples || !targets || dim <= 0 || n <= 0 || stride < dim) {
        return 0.0f;
    }

    for (int i = 0; i < n; ++i) {
        const float *row = samples + i * stride;
        float pred = 0.0f;

        for (int j = 0; j < dim; ++j) {
            pred += weights[j] * row[j];
        }

        float err = targets[i] - pred;
        float abs_err = (err >= 0.0f) ? err : -err;
        avg_abs_error += abs_err;

        if (abs_err >= update_threshold) {
            for (int j = 0; j < dim; ++j) {
                weights[j] += lr * err * row[j];
            }
        }
    }

    return avg_abs_error / (float)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float fit_epoch_strided(float *weights, int dim, const float *samples, const float *targets, int n, int stride, float lr, float update_threshold)
{
    float avg_abs_error = 0.0f;
    if (!weights || !samples || !targets || dim <= 0 || n <= 0 || stride < dim) {
        return 0.0f;
    }

    for (int i = 0; i < n; ++i) {
        const float *row = samples + (ptrdiff_t)i * (ptrdiff_t)stride;
        float pred;
        {
            size_t vl_acc = __riscv_vsetvl_e32m1((size_t)dim);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl_acc);

            int j = 0;
            while (j < dim) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(dim - j));
                vfloat32m1_t vrow = __riscv_vle32_v_f32m1(row + j, vl);
                vfloat32m1_t vw = __riscv_vle32_v_f32m1(weights + j, vl);
                vacc = __riscv_vfmacc_vv_f32m1(vacc, vw, vrow, vl);
                j += (int)vl;
            }

            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl_acc);
            vfloat32m1_t vs = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vz, vl_acc);
            pred = __riscv_vfmv_f_s_f32m1_f32(vs);
        }

        float err = targets[i] - pred;
        float abs_err = (err >= 0.0f) ? err : -err;
        avg_abs_error += abs_err;

        if (abs_err >= update_threshold) {
            float scale = lr * err;
            int j = 0;
            while (j < dim) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(dim - j));
                vfloat32m1_t vrow = __riscv_vle32_v_f32m1(row + j, vl);
                vfloat32m1_t vw = __riscv_vle32_v_f32m1(weights + j, vl);
                vfloat32m1_t vdelta = __riscv_vfmul_vf_f32m1(vrow, scale, vl);
                vfloat32m1_t vnew = __riscv_vfadd_vv_f32m1(vw, vdelta, vl);
                __riscv_vse32_v_f32m1(weights + j, vnew, vl);
                j += (int)vl;
            }
        }
    }

    return avg_abs_error / (float)n;
}
