/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4606
 * Dataset record id: teacher::codenet_b26ae322385087ce_simple_seed::grounded_direct_v1
 * sample_id: codenet_b26ae322385087ce_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve_fp(const float *a, float *out, int n, float k) {
    float penalty = 0.0f;
    float prev = 0.0f;
    int ok = 1;

    if (n > 0) {
        prev = a[0];
        out[0] = prev;
        for (int i = 1; i < n; ++i) {
            float cur = a[i];
            float diff = cur - prev;
            penalty += (diff <= 0.0f);
            out[i] = cur - penalty;
            prev = cur;
        }
        ok = (penalty < k);
    }

    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_fp(const float *a, float *out, int n, float k)
{
    float penalty = 0.0f;
    float prev = 0.0f;
    int ok = 1;

    if (n > 0) {
        prev = a[0];
        out[0] = prev;

        int i = 1;
        while (i < n) {
            float cur = a[i];
            float diff = cur - prev;

            if (diff > 0.0f) {
                int j = i + 1;
                while (j < n) {
                    float d = a[j] - a[j - 1];
                    if (!(d > 0.0f))
                        break;
                    ++j;
                }

                const float neg_penalty = -penalty;
                int idx = i;
                while (idx < j) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(j - idx));
                    vfloat32m1_t va = __riscv_vle32_v_f32m1(a + idx, vl);
                    vfloat32m1_t vout = __riscv_vfadd_vf_f32m1(va, neg_penalty, vl);
                    __riscv_vse32_v_f32m1(out + idx, vout, vl);
                    idx += (int)vl;
                }

                prev = a[j - 1];
                i = j;
            } else {
                if (diff <= 0.0f)
                    penalty += 1.0f;

                out[i] = cur - penalty;

                prev = cur;
                ++i;
            }
        }

        ok = (penalty < k);
    }

    return ok;
}
