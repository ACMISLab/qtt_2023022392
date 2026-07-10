/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5426
 * Dataset record id: teacher::codenet_d7fefa49d368f249_variant_a::grounded_direct_v1
 * sample_id: codenet_d7fefa49d368f249_variant_a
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
int collect_flagged_stride_sums(const int *flag, const float *values, int n, int stride, float threshold, int *indices, float *prefix_sum) {
    int count = 0;
    float running = 0.0f;

    for (int i = 2; i < n; ++i) {
        float local = 0.0f;
        int base = i * stride;

        for (int j = 0; j < stride; ++j) {
            local += values[base + j];
        }

        if (flag[i] != 0 && local >= threshold) {
            indices[count] = i;
            running += local;
            prefix_sum[count] = running;
            ++count;
        } else if (flag[i] == 0 && local < 0.0f) {
            running -= 0.5f * local;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_flagged_stride_sums(const int *flag, const float *values, int n, int stride, float threshold, int *indices, float *prefix_sum)
{
    int count = 0;
    float running = 0.0f;
    for (int i = 2; i < n; ++i) {
        float local = 0.0f;
        const int base = i * stride;

        for (int j = 0; j < stride;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - j));
            const vfloat32m1_t v = __riscv_vle32_v_f32m1(values + base + j, vl);
            const vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(local, vl);
            const vfloat32m1_t vres = __riscv_vfredosum_vs_f32m1_f32m1(v, vacc, vl);
            local = __riscv_vfmv_f_s_f32m1_f32(vres);
            j += (int)vl;
        }

        if (flag[i] != 0 && local >= threshold) {
            indices[count] = i;
            running += local;
            prefix_sum[count] = running;
            ++count;
        } else if (flag[i] == 0 && local < 0.0f) {
            running -= 0.5f * local;
        }
    }

    return count;
}
