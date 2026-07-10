/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0872
 * Dataset record id: teacher::codenet_16269d7ff41c8e0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_16269d7ff41c8e0c_simple_seed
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
int collect_erased_positions(const int cell_row[restrict static 5], int row, int col_left, int out_pos[restrict static 8]) {
    int count = 0;
    out_pos[2 * count] = row;
    out_pos[2 * count + 1] = col_left + 1;
    ++count;
    out_pos[2 * count] = row;
    out_pos[2 * count + 1] = col_left + 2;
    ++count;

    const int color = cell_row[col_left];
    int active = 1;
    for (int add_col = col_left + 3; add_col < 5; ++add_col) {
        const int match = active & (color == cell_row[add_col]);
        out_pos[2 * count] = row;
        out_pos[2 * count + 1] = add_col;
        count += match;
        active = match;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_erased_positions(const int cell_row[restrict static 5], int row, int col_left, int out_pos[restrict static 8])
{
    int count = 0;
    out_pos[2 * count] = row;
    out_pos[2 * count + 1] = col_left + 1;
    ++count;
    out_pos[2 * count] = row;
    out_pos[2 * count + 1] = col_left + 2;
    ++count;

    const int color = cell_row[col_left];

    const int start_col = col_left + 3;
    if (start_col < 5) {
        size_t rem = (size_t)(5 - start_col); /* 1..2 */
        size_t vl = __riscv_vsetvl_e32m1(rem);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(cell_row + start_col), vl);
        vbool32_t match = __riscv_vmseq_vx_i32m1_b32(v, color, vl);
        vbool32_t mismatch = __riscv_vmnot_m_b32(match, vl);
        long first_mismatch = __riscv_vfirst_m_b32(mismatch, vl);
        size_t prefix_matches = (first_mismatch < 0) ? vl : (size_t)first_mismatch;

        if (prefix_matches >= 1) {
            out_pos[2 * count] = row;
            out_pos[2 * count + 1] = start_col;
            ++count;
        }
        if (prefix_matches >= 2) {
            out_pos[2 * count] = row;
            out_pos[2 * count + 1] = start_col + 1;
            ++count;
        }
    }

    return count;
}
