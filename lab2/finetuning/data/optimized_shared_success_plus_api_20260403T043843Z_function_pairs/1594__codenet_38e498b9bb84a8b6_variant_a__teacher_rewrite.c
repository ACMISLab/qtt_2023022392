/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1594
 * Dataset record id: teacher::codenet_38e498b9bb84a8b6_variant_a::grounded_direct_v1
 * sample_id: codenet_38e498b9bb84a8b6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int summarize_increasing_stride_paths(const int *data, int n, int stride, int value_cap, int threshold, int *best_by_value) {
    if (!data || !best_by_value || n <= 0 || stride <= 0 || value_cap <= 0) {
        return 0;
    }

    for (int v = 0; v <= value_cap; ++v) {
        best_by_value[v] = -1;
    }

    int accepted_sum = 0;
    int accepted_count = 0;

    for (int idx = 0; idx < n; ++idx) {
        int x = data[idx * stride];
        if (x < 0 || x > value_cap) {
            continue;
        }

        int candidate_best = x;
        for (int prev = 0; prev < x; ++prev) {
            int prev_sum = best_by_value[prev];
            if (prev_sum >= 0) {
                int chained = prev_sum + x;
                if (chained > candidate_best) {
                    candidate_best = chained;
                }
            }
        }

        if (candidate_best > best_by_value[x]) {
            if (best_by_value[x] >= threshold) {
                accepted_sum -= best_by_value[x];
                accepted_count--;
            }

            best_by_value[x] = candidate_best;

            if (candidate_best >= threshold) {
                accepted_sum += candidate_best;
                accepted_count++;
            }
        }
    }

    return accepted_count > 0 ? accepted_sum / accepted_count : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_increasing_stride_paths(const int *data, int n, int stride, int value_cap, int threshold, int *best_by_value)
{
    if (!data || !best_by_value || n <= 0 || stride <= 0 || value_cap <= 0) {
        return 0;
    }

    int32_t *best_i32 = (int32_t *)best_by_value;
    {
        int v = 0;
        while (v <= value_cap) {
            size_t remaining = (size_t)value_cap - (size_t)v + 1u;
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t fill = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(best_i32 + v, fill, vl);
            v += (int)vl;
        }
    }

    int accepted_sum = 0;
    int accepted_count = 0;

    const int32_t *data_i32 = (const int32_t *)data;
    for (int idx = 0; idx < n; ++idx) {
        int x = (int)data_i32[(ptrdiff_t)idx * (ptrdiff_t)stride];
        if (x < 0 || x > value_cap) {
            continue;
        }

        int candidate_best = x;
        if (x > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)x);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

            const int32_t neg_inf = (int32_t)(-2147483647 - 1);
            vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);

            for (int prev = 0; prev < x; prev += (int)vlmax) {
                size_t remaining = (size_t)x - (size_t)prev;
                vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                vint32m1_t vprev = __riscv_vle32_v_i32m1_m(active, best_i32 + prev, vlmax);
                vbool32_t mvalid = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(vprev, 0, vlmax), active, vlmax);
                vmaxv = __riscv_vmax_vv_i32m1_m(mvalid, vmaxv, vprev, vlmax);
            }

            vint32m1_t vneg_inf = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);
            vint32m1_t vmax1 = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vneg_inf, vlmax);
            int max_prev = __riscv_vmv_x_s_i32m1_i32(vmax1);
            if (max_prev >= 0) {
                candidate_best = max_prev + x;
            }
        }

        int old_best = best_i32[x];
        if (candidate_best > old_best) {
            if (old_best >= threshold) {
                accepted_sum -= old_best;
                accepted_count--;
            }

            best_i32[x] = candidate_best;

            if (candidate_best >= threshold) {
                accepted_sum += candidate_best;
                accepted_count++;
            }
        }
    }

    return accepted_count > 0 ? accepted_sum / accepted_count : 0;
}
