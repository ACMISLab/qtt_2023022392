/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7301
 * Dataset record id: teacher::codenet_bf9ee26c5c4af8e7_variant_a::grounded_direct_v1
 * sample_id: codenet_bf9ee26c5c4af8e7_variant_a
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
void build_augmented_rows_and_metric(const float *a, const float *b, float *aug, float *row_metric, int n, int ld_aug, int step) {
    if (n <= 0 || ld_aug <= n) {
        return;
    }
    if (step < 1) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        const float *src_row = a + i * n;
        float *dst_row = aug + i * ld_aug;
        float acc = 0.0f;

        for (int j = 0; j < n; ++j) {
            dst_row[j] = src_row[j];
        }

        for (int j = 0; j < n; j += step) {
            float v = dst_row[j];
            if (v >= 0.0f) {
                acc += v;
            } else {
                acc -= v;
            }
        }

        dst_row[n] = b[i];
        if (b[i] >= 0.0f) {
            acc += 0.5f * b[i];
        } else {
            acc -= b[i];
        }

        row_metric[i] = acc;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_augmented_rows_and_metric(const float *a, const float *b, float *aug, float *row_metric, int n, int ld_aug, int step)
{
    if (n <= 0 || ld_aug <= n) {
        return;
    }
    if (step < 1) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        const float *src_row = a + (int64_t)i * n;
        float *dst_row = aug + (int64_t)i * ld_aug;
        float acc = 0.0f;

        if (step == 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n);
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            int j = 0;
            int chunk = (int)vl;
            for (; j + chunk <= n; j += chunk) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + j, vl);
                __riscv_vse32_v_f32m1(dst_row + j, v, vl);
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(v, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vabs, vl);
            }

            float tail_sum = 0.0f;
            for (; j < n; ++j) {
                float v = src_row[j];
                dst_row[j] = v;
                tail_sum += (v >= 0.0f) ? v : -v;
            }

            vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vsum, v0, vl);
            float vec_sum = 0.0f;
            __riscv_vse32_v_f32m1(&vec_sum, red, (size_t)1);
            acc = vec_sum + tail_sum;
        } else {
            for (int j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + j, vl);
                __riscv_vse32_v_f32m1(dst_row + j, v, vl);
                j += (int)vl;
            }

            for (int j = 0; j < n; j += step) {
                float v = dst_row[j];
                if (v >= 0.0f) {
                    acc += v;
                } else {
                    acc -= v;
                }
            }
        }

        dst_row[n] = b[i];
        if (b[i] >= 0.0f) {
            acc += 0.5f * b[i];
        } else {
            acc -= b[i];
        }

        row_metric[i] = acc;
    }
}
