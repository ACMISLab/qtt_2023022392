/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6939
 * Dataset record id: teacher::codenet_882b9a6122a67bb3_variant_a::grounded_direct_v1
 * sample_id: codenet_882b9a6122a67bb3_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int refine_strided_costs(const int *weight_matrix,
                         int n,
                         int row_stride,
                         int step,
                         int inf_cost,
                         const int *odd_penalty,
                         int *best_cost,
                         int *parent,
                         unsigned char *fixed) {
    if (!weight_matrix || !best_cost || !parent || !fixed || n <= 0 || row_stride < n) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    int updates = 0;

    for (int round = 0; round < n; ++round) {
        int pivot = -1;
        int pivot_cost = inf_cost;

        for (int i = 0; i < n; ++i) {
            int c = best_cost[i];
            if (!fixed[i] && c != inf_cost && c < pivot_cost) {
                pivot_cost = c;
                pivot = i;
            }
        }

        if (pivot < 0) {
            break;
        }

        fixed[pivot] = 1;
        const int *row = weight_matrix + pivot * row_stride;

        for (int phase = 0; phase < step; ++phase) {
            for (int j = phase; j < n; j += step) {
                if (fixed[j]) {
                    continue;
                }

                int w = row[j];
                if (w <= 0 || w >= inf_cost) {
                    continue;
                }

                int penalty = 0;
                if (odd_penalty && ((j - pivot) & 1) && odd_penalty[j] > 0) {
                    penalty = odd_penalty[j];
                }

                long long candidate = (long long)pivot_cost + (long long)w + (long long)penalty;
                if (candidate < (long long)best_cost[j] && candidate < (long long)inf_cost) {
                    best_cost[j] = (int)candidate;
                    parent[j] = pivot;
                    ++updates;
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_strided_costs(const int *weight_matrix,
                         int n,
                         int row_stride,
                         int step,
                         int inf_cost,
                         const int *odd_penalty,
                         int *best_cost,
                         int *parent,
                         unsigned char *fixed)
{
    if (!weight_matrix || !best_cost || !parent || !fixed || n <= 0 || row_stride < n) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    int updates = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int round = 0; round < n; ++round) {
        int pivot = -1;
        int pivot_cost = inf_cost;

        vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(inf_cost, vlmax);
        for (int base = 0; base < n; base += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(n - base);
            const vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            vint32m1_t v_best = __riscv_vle32_v_i32m1_m(m_valid, (const int32_t *)(best_cost + base), vlmax);
            v_best = __riscv_vmerge_vxm_i32m1(v_best, inf_cost, m_valid, vlmax);

            vuint8mf4_t v_fixed = __riscv_vle8_v_u8mf4_m(m_valid, (const uint8_t *)(fixed + base), vlmax);
            v_fixed = __riscv_vmerge_vxm_u8mf4(v_fixed, 1, m_valid, vlmax);

            const vbool32_t m_not_fixed = __riscv_vmseq_vx_u8mf4_b32(v_fixed, 0, vlmax);
            const vbool32_t m_not_inf = __riscv_vmsne_vx_i32m1_b32(v_best, inf_cost, vlmax);
            const vbool32_t m_eligible = __riscv_vmand_mm_b32(
                __riscv_vmand_mm_b32(m_valid, m_not_fixed, vlmax), m_not_inf, vlmax);

            const vint32m1_t v_candidate = __riscv_vmerge_vxm_i32m1(v_best, inf_cost, m_eligible, vlmax);
            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, v_candidate, vlmax);
        }

        vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, __riscv_vmv_v_x_i32m1(inf_cost, vlmax), vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&pivot_cost, vmin_red, (size_t)1);

        if (pivot_cost == inf_cost) {
            break;
        }

        for (int base = 0; base < n; base += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(n - base);
            const vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            vint32m1_t v_best = __riscv_vle32_v_i32m1_m(m_valid, (const int32_t *)(best_cost + base), vlmax);
            v_best = __riscv_vmerge_vxm_i32m1(v_best, inf_cost, m_valid, vlmax);

            vuint8mf4_t v_fixed = __riscv_vle8_v_u8mf4_m(m_valid, (const uint8_t *)(fixed + base), vlmax);
            v_fixed = __riscv_vmerge_vxm_u8mf4(v_fixed, 1, m_valid, vlmax);

            vbool32_t m = __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_u8mf4_b32(v_fixed, 0, vlmax), vlmax);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vx_i32m1_b32(v_best, pivot_cost, vlmax), vlmax);
            m = __riscv_vmand_mm_b32(m, __riscv_vmsne_vx_i32m1_b32(v_best, inf_cost, vlmax), vlmax);

            const long first = __riscv_vfirst_m_b32(m, vlmax);
            if (first >= 0) {
                pivot = base + (int)first;
                break;
            }
        }

        if (pivot < 0) {
            break;
        }

        fixed[pivot] = 1;
        const int *row = weight_matrix + (ptrdiff_t)pivot * (ptrdiff_t)row_stride;

        for (int phase = 0; phase < step; ++phase) {
            for (int j = phase; j < n; j += step) {
                if (fixed[j]) {
                    continue;
                }

                int w = row[j];
                if (w <= 0 || w >= inf_cost) {
                    continue;
                }

                int penalty = 0;
                if (odd_penalty && ((j - pivot) & 1) && odd_penalty[j] > 0) {
                    penalty = odd_penalty[j];
                }

                long long candidate = (long long)pivot_cost + (long long)w + (long long)penalty;
                if (candidate < (long long)best_cost[j] && candidate < (long long)inf_cost) {
                    best_cost[j] = (int)candidate;
                    parent[j] = pivot;
                    ++updates;
                }
            }
        }
    }

    return updates;
}
