/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0326
 * Dataset record id: teacher::codenet_0276deeb462e2973_variant_a::grounded_direct_v1
 * sample_id: codenet_0276deeb462e2973_variant_a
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
int count_prefix_repeats_strided(const int *values, int n,
                                 const int *index_list, int m,
                                 int stride, int *repeat_counts)
{
    int total_processed = 0;
    int total_matches = 0;

    if (values == 0 || index_list == 0 || repeat_counts == 0 || n <= 0 || m <= 0 || stride <= 0) {
        return 0;
    }

    for (int k = 0; k < m; ++k) {
        repeat_counts[k] = 0;
    }

    for (int k = 0; k < m; ++k) {
        int idx = index_list[k];
        if (idx < 0 || idx >= n) {
            continue;
        }

        int pivot = values[idx];
        int start = idx % stride;
        total_processed++;

        for (int i = start; i <= idx; i += stride) {
            if (values[i] == pivot) {
                repeat_counts[k] += 1;
                total_matches += 1;
            } else if (values[i] < pivot) {
                repeat_counts[k] += (pivot - values[i] == 1);
            }
        }
    }

    return total_matches + total_processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prefix_repeats_strided(const int *values, int n,
                                 const int *index_list, int m,
                                 int stride, int *repeat_counts)
{
    int total_processed = 0;
    int total_matches = 0;

    if (values == 0 || index_list == 0 || repeat_counts == 0 || n <= 0 || m <= 0 || stride <= 0) {
        return 0;
    }

    for (int k = 0; k < m; ++k) {
        repeat_counts[k] = 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int int_min = (-2147483647 - 1);

    for (int k = 0; k < m; ++k) {
        const int idx = index_list[k];
        if (idx < 0 || idx >= n) {
            continue;
        }

        const int pivot = values[idx];
        const int start = idx % stride;
        const int count = ((idx - start) / stride) + 1;
        int processed = 0;
        int repeat = 0;
        total_processed += 1;

        while (processed < count) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            const int *base = values + start + (processed * stride);
            const vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, pivot, vl);
            vint32m1_t v_eq = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq, vl);
            vint32m1_t red_eq = __riscv_vredsum_vs_i32m1_i32m1(v_eq, vzero, vl);
            int eq_cnt = 0;
            __riscv_vse32_v_i32m1(&eq_cnt, red_eq, 1);

            int m1_cnt = 0;
            if (pivot != int_min) {
                const int pivot_m1 = pivot - 1;
                vbool32_t m_m1 = __riscv_vmseq_vx_i32m1_b32(vs, pivot_m1, vl);
                vint32m1_t v_m1 = __riscv_vmerge_vvm_i32m1(vzero, vone, m_m1, vl);
                vint32m1_t red_m1 = __riscv_vredsum_vs_i32m1_i32m1(v_m1, vzero, vl);
                __riscv_vse32_v_i32m1(&m1_cnt, red_m1, 1);
            }

            repeat += eq_cnt + m1_cnt;
            total_matches += eq_cnt;
            processed += (int)vl;
        }

        repeat_counts[k] = repeat;
    }

    return total_matches + total_processed;
}
