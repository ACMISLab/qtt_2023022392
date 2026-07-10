/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1135
 * Dataset record id: teacher::codenet_28341a8dd6125e21_simple_seed::grounded_direct_v1
 * sample_id: codenet_28341a8dd6125e21_simple_seed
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
double simple_seed_process_events(const float *events, int n, float *state) {
    double ans = 0.0;
    for (int i = 0; i < n; ++i) {
        float e = events[i];
        float ae = (e >= 0.0f) ? e : -e;
        int idx = (int)(ae - 1.0f);
        int pos = (e > 0.0f);
        int neg = (e < 0.0f);
        float oldv = state[idx];
        float newv = oldv + (float)pos * (1.0f - oldv) - (float)neg * oldv;
        state[idx] = newv;
        ans += (double)newv;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_process_events(const float *events, int n, float *state)
{
    double ans = 0.0;
    float tmp[256];

    for (int i = 0; i < n; ) {
        int remaining = n - i;
        int max_check = remaining < 256 ? remaining : 256;

        float e0 = events[i];
        float ae0 = (e0 >= 0.0f) ? e0 : -e0;
        int idx0 = (int)(ae0 - 1.0f);
        int sign0 = (e0 > 0.0f) ? 1 : ((e0 < 0.0f) ? -1 : 0);

        int run = 1;
        int mixed = 0;
        for (int j = 1; j < max_check; ++j) {
            float e = events[i + j];
            float ae = (e >= 0.0f) ? e : -e;
            int idx = (int)(ae - 1.0f);
            if (idx != idx0 + j) break;

            int s = (e > 0.0f) ? 1 : ((e < 0.0f) ? -1 : 0);
            if (s != sign0) mixed = 1;
            run++;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)run);

        if (!mixed) {
            if (sign0 > 0) {
                vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
                __riscv_vse32_v_f32m1(state + idx0, vone, vl);
                ans += (double)(int)vl;
                i += (int)vl;
                continue;
            }

            if (sign0 < 0) {
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                __riscv_vse32_v_f32m1(state + idx0, vzero, vl);
                i += (int)vl;
                continue;
            }

            vfloat32m1_t vold = __riscv_vle32_v_f32m1(state + idx0, vl);
            __riscv_vse32_v_f32m1(tmp, vold, vl);
            for (size_t j = 0; j < vl; ++j) ans += (double)tmp[j];
            i += (int)vl;
            continue;
        }

        for (size_t j = 0; j < vl; ++j) {
            float e = events[i + (int)j];
            float ae = (e >= 0.0f) ? e : -e;
            int idx = (int)(ae - 1.0f);
            float oldv = state[idx];
            float newv = (e > 0.0f) ? 1.0f : ((e < 0.0f) ? 0.0f : oldv);
            state[idx] = newv;
            ans += (double)newv;
        }
        i += (int)vl;
    }

    return ans;
}
