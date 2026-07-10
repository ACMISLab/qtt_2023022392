/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5875
 * Dataset record id: teacher::codenet_f7736a1b31c36bea_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7736a1b31c36bea_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int row_pattern_exists_or_inverse(int *row, int r, int i, const unsigned int *prow_masks, int prow_count)
{
    row[i] = 1;
    unsigned int str1 = 0u;
    unsigned int str2 = 0u;
    int limit = (r < 32) ? r : 32;

    for (int j = 0; j < limit; ++j) {
        unsigned int bit = (row[j] != 0);
        str1 |= bit << j;
        str2 |= (1u - bit) << j;
    }

    for (int k = 0; k < prow_count; ++k) {
        if (prow_masks[k] == str1 || prow_masks[k] == str2) {
            return 1;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int row_pattern_exists_or_inverse(int *row, int r, int i, const unsigned int *prow_masks, int prow_count)
{
    row[i] = 1;
    unsigned int str1 = 0u;
    unsigned int str2 = 0u;
    int limit = (r < 32) ? r : 32;

    for (int j = 0; j < limit; ++j) {
        unsigned int bit = (row[j] != 0);
        str1 |= bit << j;
        str2 |= (1u - bit) << j;
    }

    const uint32_t target1 = (uint32_t)str1;
    const uint32_t target2 = (uint32_t)str2;
    const uint32_t *pm = (const uint32_t *)prow_masks;

    int k = 0;
    while (k < prow_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(prow_count - k));
        vuint32m1_t v = __riscv_vle32_v_u32m1(pm + k, vl);

        vbool32_t m1 = __riscv_vmseq_vx_u32m1_b32(v, target1, vl);
        vbool32_t m2 = __riscv_vmseq_vx_u32m1_b32(v, target2, vl);
        vbool32_t m = __riscv_vmor_mm_b32(m1, m2, vl);
        if (__riscv_vfirst_m_b32(m, vl) >= 0) {
            return 1;
        }

        k += (int)vl;
    }

    return 0;
}
