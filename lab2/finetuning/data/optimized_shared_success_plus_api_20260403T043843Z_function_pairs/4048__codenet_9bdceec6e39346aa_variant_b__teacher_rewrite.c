/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4048
 * Dataset record id: teacher::codenet_9bdceec6e39346aa_variant_b::grounded_direct_v1
 * sample_id: codenet_9bdceec6e39346aa_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void propagate_region_sizes(
    int rows,
    int cols,
    const int parent_r[rows][cols],
    const int parent_c[rows][cols],
    int order_len,
    const int order[][2],
    int size_out[rows][cols]
) {
    int r, c, k;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (parent_r[r][c] >= 0 && parent_c[r][c] >= 0) {
                size_out[r][c] = 1;
            } else {
                size_out[r][c] = 0;
            }
        }
    }

    for (k = 0; k < order_len; ++k) {
        int cr = order[k][0];
        int cc = order[k][1];
        if (cr < 0 || cr >= rows || cc < 0 || cc >= cols) {
            continue;
        }
        if (size_out[cr][cc] == 0) {
            continue;
        }

        int pr = parent_r[cr][cc];
        int pc = parent_c[cr][cc];
        if (pr >= 0 && pr < rows && pc >= 0 && pc < cols && (pr != cr || pc != cc)) {
            size_out[pr][pc] += size_out[cr][cc];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_region_sizes(int rows, int cols, const int parent_r[rows][cols], const int parent_c[rows][cols], int order_len, const int order[][2], int size_out[rows][cols])
{
    int r, c, k;

    for (r = 0; r < rows; ++r) {
        const int *pr_row = parent_r[r];
        const int *pc_row = parent_c[r];
        int *out_row = size_out[r];
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vpr = __riscv_vle32_v_i32m1((const int32_t *)(pr_row + c), vl);
            vint32m1_t vpc = __riscv_vle32_v_i32m1((const int32_t *)(pc_row + c), vl);
            vbool32_t m_pr = __riscv_vmsgt_vx_i32m1_b32(vpr, -1, vl);
            vbool32_t m_pc = __riscv_vmsgt_vx_i32m1_b32(vpc, -1, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_pr, m_pc, vl);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vz, 1, m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);
            c += (int)vl;
        }
    }

    for (k = 0; k < order_len; ++k) {
        int cr = order[k][0];
        int cc = order[k][1];
        if (cr < 0 || cr >= rows || cc < 0 || cc >= cols) {
            continue;
        }
        if (size_out[cr][cc] == 0) {
            continue;
        }

        int pr = parent_r[cr][cc];
        int pc = parent_c[cr][cc];
        if (pr >= 0 && pr < rows && pc >= 0 && pc < cols && (pr != cr || pc != cc)) {
            size_out[pr][pc] += size_out[cr][cc];
        }
    }
}
