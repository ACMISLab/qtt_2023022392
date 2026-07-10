/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4551
 * Dataset record id: teacher::codenet_aff36c0f53d3a0bc_variant_a::grounded_direct_v1
 * sample_id: codenet_aff36c0f53d3a0bc_variant_a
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
int assign_jobs_min_cost_strided(
    const int *cost,
    const unsigned char *allowed,
    int job_count,
    int slot_count,
    int row_stride,
    int *slot_taken,
    int *job_to_slot,
    int *total_cost)
{
    if (!cost || !allowed || !slot_taken || !job_to_slot || !total_cost) {
        return -1;
    }
    if (job_count < 0 || slot_count <= 0 || row_stride < slot_count) {
        return -1;
    }

    int assigned = 0;
    int sum_cost = 0;

    for (int j = 0; j < job_count; ++j) {
        const int *cost_row = cost + j * row_stride;
        const unsigned char *allow_row = allowed + j * row_stride;
        int best_slot = -1;
        int best_cost = 0;

        for (int s = 0; s < slot_count; ++s) {
            if (allow_row[s] == 0 || slot_taken[s] != 0) {
                continue;
            }
            int c = cost_row[s];
            if (best_slot < 0 || c < best_cost || (c == best_cost && s < best_slot)) {
                best_slot = s;
                best_cost = c;
            }
        }

        if (best_slot >= 0) {
            slot_taken[best_slot] = 1;
            job_to_slot[j] = best_slot;
            sum_cost += best_cost;
            assigned += 1;
        } else {
            job_to_slot[j] = -1;
        }
    }

    *total_cost = sum_cost;
    return assigned;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int assign_jobs_min_cost_strided(const int *cost, const unsigned char *allowed, int job_count,
                                 int slot_count, int row_stride, int *slot_taken, int *job_to_slot,
                                 int *total_cost)
{
    if (!cost || !allowed || !slot_taken || !job_to_slot || !total_cost) {
        return -1;
    }
    if (job_count < 0 || slot_count <= 0 || row_stride < slot_count) {
        return -1;
    }

    int assigned = 0;
    int sum_cost = 0;

    for (int j = 0; j < job_count; ++j) {
        const int *cost_row = cost + (ptrdiff_t)j * (ptrdiff_t)row_stride;
        const unsigned char *allow_row = allowed + (ptrdiff_t)j * (ptrdiff_t)row_stride;
        int best_slot = -1;
        int best_cost = 0;

        for (int s = 0; s < slot_count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(slot_count - s));

            vint32m1_t vcost = __riscv_vle32_v_i32m1(cost_row + s, vl);
            vuint8mf4_t vallow = __riscv_vle8_v_u8mf4(allow_row + s, vl);
            vint32m1_t vtaken = __riscv_vle32_v_i32m1(slot_taken + s, vl);

            vbool32_t m_allow = __riscv_vmsne_vx_u8mf4_b32(vallow, 0, vl);
            vbool32_t m_free = __riscv_vmseq_vx_i32m1_b32(vtaken, 0, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_allow, m_free, vl);

            long first_valid = __riscv_vfirst_m_b32(m_valid, vl);
            if (first_valid >= 0) {
                vbool32_t m_invalid = __riscv_vmnot_m_b32(m_valid, vl);
                vcost = __riscv_vmax_vx_i32m1_m(m_invalid, vcost, INT_MAX, vl);

                vint32m1_t vbig = __riscv_vmv_v_x_i32m1(INT_MAX, vl);
                vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vcost, vbig, vl);
                int min_cost = __riscv_vmv_x_s_i32m1_i32(vred);

                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vcost, min_cost, vl);
                vbool32_t m_best = __riscv_vmand_mm_b32(m_eq, m_valid, vl);
                long lane = __riscv_vfirst_m_b32(m_best, vl);
                if (lane >= 0) {
                    int idx = s + (int)lane;
                    if (best_slot < 0 || min_cost < best_cost ||
                        (min_cost == best_cost && idx < best_slot)) {
                        best_slot = idx;
                        best_cost = min_cost;
                    }
                }
            }

            s += (int)vl;
        }

        if (best_slot >= 0) {
            slot_taken[best_slot] = 1;
            job_to_slot[j] = best_slot;
            sum_cost += best_cost;
            assigned += 1;
        } else {
            job_to_slot[j] = -1;
        }
    }

    *total_cost = sum_cost;
    return assigned;
}
