/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5131
 * Dataset record id: teacher::codenet_ca5bba868e376cb2_variant_a::grounded_direct_v1
 * sample_id: codenet_ca5bba868e376cb2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compute_strided_penalized_cost(const int *samples, int length, int stride, int penalty, int *cost) {
    if (samples == 0 || cost == 0 || length <= 0 || stride <= 0 || penalty < 0) {
        return 0;
    }

    cost[0] = samples[0];
    int total = cost[0];

    for (int i = 1; i < length; ++i) {
        int x = samples[i * stride];
        int prev_x = samples[(i - 1) * stride];

        int best = cost[i - 1] + penalty;
        if (i > 1) {
            int jump = cost[i - 2] + 2 * penalty;
            if (jump < best) {
                best = jump;
            }
        }

        int trend = cost[i - 1];
        if (x < prev_x) {
            trend += penalty;
        } else if (x > prev_x) {
            trend -= penalty / 2;
        }
        if (trend < best) {
            best = trend;
        }

        int updated = x + best;
        if ((i & 3) == 0 && i >= 3) {
            int local_min = cost[i - 1];
            if (cost[i - 2] < local_min) {
                local_min = cost[i - 2];
            }
            if (cost[i - 3] < local_min) {
                local_min = cost[i - 3];
            }
            if (local_min < updated) {
                updated = (updated + local_min) / 2;
            }
        }

        cost[i] = updated;
        total += updated;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_strided_penalized_cost(const int *samples, int length, int stride, int penalty, int *cost)
{
    if (samples == 0 || cost == 0 || length <= 0 || stride <= 0 || penalty < 0) {
        return 0;
    }

    cost[0] = samples[0];

    for (int i = 1; i < length; ++i) {
        int x = samples[i * stride];
        int prev_x = samples[(i - 1) * stride];

        int best = cost[i - 1] + penalty;
        if (i > 1) {
            int jump = cost[i - 2] + 2 * penalty;
            if (jump < best) {
                best = jump;
            }
        }

        int trend = cost[i - 1];
        if (x < prev_x) {
            trend += penalty;
        } else if (x > prev_x) {
            trend -= penalty / 2;
        }
        if (trend < best) {
            best = trend;
        }

        int updated = x + best;
        if ((i & 3) == 0 && i >= 3) {
            int local_min = cost[i - 1];
            if (cost[i - 2] < local_min) {
                local_min = cost[i - 2];
            }
            if (cost[i - 3] < local_min) {
                local_min = cost[i - 3];
            }
            if (local_min < updated) {
                updated = (updated + local_min) / 2;
            }
        }

        cost[i] = updated;
    }

    size_t n = (size_t)length;
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (size_t base = 0; base < n; base += vl) {
        size_t remaining = n - base;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned int)remaining, vl);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, cost + base, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
