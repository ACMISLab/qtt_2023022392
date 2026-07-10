/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6983
 * Dataset record id: teacher::codenet_9d81648b7e970aa7_variant_a::grounded_direct_v1
 * sample_id: codenet_9d81648b7e970aa7_variant_a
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
int build_conditioned_augmented_rows(const float *a, const float *b, float *out, int n, int lda, int step, float threshold) {
    int s = step > 0 ? step : 1;
    int kept = 0;

    for (int i = 0; i < n; ++i) {
        float score = 0.0f;
        for (int j = 0; j < n; j += s) {
            float v = a[i * lda + j];
            score += (v >= 0.0f) ? v : -v;
        }

        if (score >= threshold) {
            int dst = kept * (n + 1);
            float prev = a[i * lda];

            for (int j = 0; j < n; ++j) {
                float v = a[i * lda + j];
                if (j > 0 && (j % s) == 0) {
                    v = 0.5f * (v + prev);
                }
                out[dst + j] = v;
                prev = a[i * lda + j];
            }

            out[dst + n] = b[i];
            ++kept;
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_conditioned_augmented_rows(const float *a, const float *b, float *out, int n, int lda, int step, float threshold)
{
    int s = step > 0 ? step : 1;
    int kept = 0;
    ptrdiff_t stride_bytes = (ptrdiff_t)s * (ptrdiff_t)sizeof(float);

    for (int i = 0; i < n; ++i) {
        const float *row = a + (ptrdiff_t)i * (ptrdiff_t)lda;
        float score = 0.0f;

        {
            int cnt = (n + s - 1) / s;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            int j = 0;
            int t = 0;
            while (t < cnt) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - t));
                vfloat32m1_t vx = __riscv_vlse32_v_f32m1(row + j, stride_bytes, vl);
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vx, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vabs, vl);
                t += (int)vl;
                j += (int)vl * s;
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            __riscv_vse32_v_f32m1(&score, vred, 1);
        }

        if (score >= threshold) {
            int dst = kept * (n + 1);
            float *dst_row = out + dst;

            for (int j = 0; j < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vfloat32m1_t vx = __riscv_vle32_v_f32m1(row + j, vl);
                __riscv_vse32_v_f32m1(dst_row + j, vx, vl);
                j += (int)vl;
            }

            if (s < n) {
                int cnt = (n - 1) / s;
                int t = 0;
                while (t < cnt) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - t));
                    ptrdiff_t off = (ptrdiff_t)t * (ptrdiff_t)s;
                    vfloat32m1_t vcur = __riscv_vlse32_v_f32m1(row + s + off, stride_bytes, vl);
                    vfloat32m1_t vpre = __riscv_vlse32_v_f32m1(row + (s - 1) + off, stride_bytes, vl);
                    vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vcur, vpre, vl);
                    vfloat32m1_t vavg = __riscv_vfmul_vf_f32m1(vsum, 0.5f, vl);
                    __riscv_vsse32_v_f32m1(dst_row + s + off, stride_bytes, vavg, vl);
                    t += (int)vl;
                }
            }

            dst_row[n] = b[i];
            ++kept;
        }
    }

    return kept;
}
