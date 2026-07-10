/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0327
 * Dataset record id: teacher::codenet_0276deeb462e2973_variant_b::grounded_direct_v1
 * sample_id: codenet_0276deeb462e2973_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int append_row_and_accumulate_matches(int max_rows, int cols, int table[max_rows][cols], int hit_count[max_rows], int *used_rows, const int candidate[cols])
{
    int insert_idx;
    int i, j;
    int matches = 0;

    if (max_rows <= 0 || cols <= 0 || table == 0 || hit_count == 0 || used_rows == 0 || candidate == 0) {
        return -1;
    }

    insert_idx = *used_rows;
    if (insert_idx < 0 || insert_idx >= max_rows) {
        return -2;
    }

    for (j = 0; j < cols; ++j) {
        table[insert_idx][j] = candidate[j];
    }
    hit_count[insert_idx] = 0;
    *used_rows = insert_idx + 1;

    for (i = 0; i <= insert_idx; ++i) {
        int same = 1;
        for (j = 0; j < cols; ++j) {
            if (table[i][j] != table[insert_idx][j]) {
                same = 0;
                break;
            }
        }
        if (same) {
            hit_count[i] += 1;
            matches += 1;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int append_row_and_accumulate_matches(int max_rows, int cols, int table[max_rows][cols], int hit_count[max_rows], int *used_rows, const int candidate[cols])
{
    int insert_idx;
    int i;
    int matches = 0;

    if (max_rows <= 0 || cols <= 0 || table == 0 || hit_count == 0 || used_rows == 0 || candidate == 0) {
        return -1;
    }

    insert_idx = *used_rows;
    if (insert_idx < 0 || insert_idx >= max_rows) {
        return -2;
    }

    {
        int *dst = table[insert_idx];
        const int *src = candidate;
        size_t remaining = (size_t)cols;
        size_t offset = 0;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + offset, vl);
            __riscv_vse32_v_i32m1(dst + offset, v, vl);
            offset += vl;
            remaining -= vl;
        }
    }

    hit_count[insert_idx] = 0;
    *used_rows = insert_idx + 1;

    const int *const insert_row = table[insert_idx];

    for (i = 0; i <= insert_idx; ++i) {
        const int *row = table[i];
        size_t remaining = (size_t)cols;
        size_t offset = 0;
        int same = 1;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v_row = __riscv_vle32_v_i32m1(row + offset, vl);
            vint32m1_t v_ins = __riscv_vle32_v_i32m1(insert_row + offset, vl);
            vbool32_t m_ne = __riscv_vmsne_vv_i32m1_b32(v_row, v_ins, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t v_mis = __riscv_vmerge_vvm_i32m1(vzero, vone, m_ne, vl);
            vint32m1_t red_mis = __riscv_vredsum_vs_i32m1_i32m1(v_mis, vzero, vl);
            int mis_cnt = 0;
            __riscv_vse32_v_i32m1(&mis_cnt, red_mis, 1);
            if (mis_cnt != 0) {
                same = 0;
                break;
            }

            offset += vl;
            remaining -= vl;
        }
        if (same) {
            hit_count[i] += 1;
            matches += 1;
        }
    }

    return matches;
}
