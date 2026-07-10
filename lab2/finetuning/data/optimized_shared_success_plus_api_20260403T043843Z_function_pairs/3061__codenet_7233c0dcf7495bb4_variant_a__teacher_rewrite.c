/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3061
 * Dataset record id: teacher::codenet_7233c0dcf7495bb4_variant_a::grounded_direct_v1
 * sample_id: codenet_7233c0dcf7495bb4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
float relax_line_costs(float *cost, float *next_cost, const float *step_penalty, int n, int max_step, int rounds)
{
    float total_gain = 0.0f;
    if (cost == 0 || next_cost == 0 || step_penalty == 0 || n <= 0 || max_step <= 0 || rounds <= 0) {
        return 0.0f;
    }

    for (int pass = 0; pass < rounds; ++pass) {
        float pass_gain = 0.0f;
        int phase = pass % max_step;

        for (int i = 0; i < n; ++i) {
            float best = cost[i];

            for (int t = 0; t < max_step; ++t) {
                int step = ((t + phase) % max_step) + 1;
                float penalty = step_penalty[step - 1];

                int left = i - step;
                if (left >= 0) {
                    float candidate = cost[left] + penalty;
                    if (candidate < best) {
                        best = candidate;
                    }
                }

                int right = i + step;
                if (right < n) {
                    float candidate = cost[right] + penalty;
                    if (candidate < best) {
                        best = candidate;
                    }
                }
            }

            next_cost[i] = best;
            if (best < cost[i]) {
                pass_gain += cost[i] - best;
            }
        }

        for (int i = 0; i < n; i += 2) {
            cost[i] = next_cost[i];
            if (i + 1 < n) {
                cost[i + 1] = next_cost[i + 1];
            }
        }

        total_gain += pass_gain;
        if (pass_gain == 0.0f) {
            break;
        }
    }

    return total_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float relax_line_costs(float *cost, float *next_cost, const float *step_penalty, int n, int max_step, int rounds)
{
    float total_gain = 0.0f;
    if (cost == 0 || next_cost == 0 || step_penalty == 0 || n <= 0 || max_step <= 0 || rounds <= 0) {
        return 0.0f;
    }

    for (int pass = 0; pass < rounds; ++pass) {
        float pass_gain = 0.0f;
        int phase = pass % max_step;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(cost + i, vl);
            __riscv_vse32_v_f32m1(next_cost + i, v, vl);
            i += (int)vl;
        }

        for (int t = 0; t < max_step; ++t) {
            int step = ((t + phase) % max_step) + 1;
            float penalty = step_penalty[step - 1];

            for (int i = step; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t base = __riscv_vle32_v_f32m1(cost + (i - step), vl);
                vfloat32m1_t cand_v = __riscv_vfadd_vf_f32m1(base, penalty, vl);
                vfloat32m1_t cur = __riscv_vle32_v_f32m1(next_cost + i, vl);
                vbool32_t m = __riscv_vmflt_vv_f32m1_b32(cand_v, cur, vl);
                __riscv_vse32_v_f32m1_m(m, next_cost + i, cand_v, vl);
                i += (int)vl;
            }

            int right_limit = n - step;
            for (int i = 0; i < right_limit; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right_limit - i));
                vfloat32m1_t base = __riscv_vle32_v_f32m1(cost + (i + step), vl);
                vfloat32m1_t cand_v = __riscv_vfadd_vf_f32m1(base, penalty, vl);
                vfloat32m1_t cur = __riscv_vle32_v_f32m1(next_cost + i, vl);
                vbool32_t m = __riscv_vmflt_vv_f32m1_b32(cand_v, cur, vl);
                __riscv_vse32_v_f32m1_m(m, next_cost + i, cand_v, vl);
                i += (int)vl;
            }
        }

        for (int i = 0; i < n; ++i) {
            float c = cost[i];
            float b = next_cost[i];
            if (b < c) {
                pass_gain += (c - b);
            }
        }

        {
            ptrdiff_t stride_bytes = (ptrdiff_t)(2 * (int)sizeof(float));
            int even_count = (n + 1) / 2;
            int odd_count = n / 2;

            for (int j = 0; j < even_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(even_count - j));
                vfloat32m1_t ve = __riscv_vlse32_v_f32m1(next_cost + (j * 2), stride_bytes, vl);
                __riscv_vsse32_v_f32m1(cost + (j * 2), stride_bytes, ve, vl);
                j += (int)vl;
            }

            for (int j = 0; j < odd_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(odd_count - j));
                vfloat32m1_t vo = __riscv_vlse32_v_f32m1(next_cost + (j * 2 + 1), stride_bytes, vl);
                __riscv_vsse32_v_f32m1(cost + (j * 2 + 1), stride_bytes, vo, vl);
                j += (int)vl;
            }
        }

        total_gain += pass_gain;
        if (pass_gain == 0.0f) {
            break;
        }
    }

    return total_gain;
}
