/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6226
 * Dataset record id: teacher::codenet_b753006fd8f919a4_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b753006fd8f919a4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void count_sum_square_pairs(const int *values, int *counts, int n) {
    int idx = 0;
    while (idx < n) {
        int i = values[idx];
        int ah = 0;
        int aw = 151;
        int hits = 0;
        while (ah < aw) {
            aw = 151;
            while (ah * ah + aw * aw > i && aw > ah) {
                aw--;
            }
            hits += (ah * ah + aw * aw == i);
            ah++;
        }
        counts[idx] = hits;
        idx++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_sum_square_pairs(const int *values, int *counts, int n)
{
    if (n <= 0) {
        return;
    }

    enum { MAX_SUM = 151 * 151 + 151 * 151 };
    static int32_t table[MAX_SUM + 1];
    static int inited = 0;

    if (!inited) {
        for (int i = 0; i <= MAX_SUM; ++i) {
            table[i] = 0;
        }

        for (int ah = 0; ah < 151; ++ah) {
            const int ah2 = ah * ah;
            for (int aw = ah + 1; aw <= 151; ++aw) {
                table[ah2 + aw * aw] += 1;
            }
        }

        inited = 1;
    }

    size_t idx = 0;
    const size_t nn = (size_t)n;
    while (idx < nn) {
        const size_t vl = __riscv_vsetvl_e32m1(nn - idx);
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(values + idx), vl);

        vbool32_t mge0 = __riscv_vmsge_vx_i32m1_b32(vin, 0, vl);
        vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vin, MAX_SUM, vl);
        vbool32_t mrange = __riscv_vmand_mm_b32(mge0, mle, vl);

        vuint32m1_t uidx = __riscv_vreinterpret_v_i32m1_u32m1(vin);
        vbool32_t mout = __riscv_vmnot_m_b32(mrange, vl);
        uidx = __riscv_vmerge_vxm_u32m1(uidx, 0u, mout, vl);

        vuint32m1_t byte_idx = __riscv_vsll_vx_u32m1(uidx, 2, vl);
        vint32m1_t vhits = __riscv_vloxei32_v_i32m1((const int32_t *)table, byte_idx, vl);

        __riscv_vse32_v_i32m1((int32_t *)(counts + idx), vhits, vl);
        idx += vl;
    }
}
