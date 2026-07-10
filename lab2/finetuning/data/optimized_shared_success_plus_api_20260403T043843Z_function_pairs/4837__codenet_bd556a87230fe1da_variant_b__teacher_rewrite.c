/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4837
 * Dataset record id: teacher::codenet_bd556a87230fe1da_variant_b::grounded_direct_v1
 * sample_id: codenet_bd556a87230fe1da_variant_b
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
int count_core_points(const int *matrix, int rows, int cols, int target, int min_neighbors) {
    int count = 0;
    if (matrix == 0 || rows < 3 || cols < 3 || min_neighbors < 0) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            if (matrix[r * cols + c] != target) {
                continue;
            }

            int neighbors = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    neighbors += (row_ptr[c + dc] == target);
                }
            }

            if (neighbors >= min_neighbors) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_core_points(const int *matrix, int rows, int cols, int target, int min_neighbors)
{
    if (matrix == 0 || rows < 3 || cols < 3 || min_neighbors < 0) {
        return 0;
    }

    int inner = cols - 2;
    size_t vl = __riscv_vsetvl_e32m1((size_t)inner);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;
    int tail_count = 0;

    for (int r = 1; r < rows - 1; ++r) {
        const int *top_row = matrix + (r - 1) * cols;
        const int *mid_row = matrix + r * cols;
        const int *bot_row = matrix + (r + 1) * cols;

        int c = 1;
        for (; c + (int)vl <= cols - 1; c += (int)vl) {
            vint32m1_t t_l = __riscv_vle32_v_i32m1(top_row + c - 1, vl);
            vint32m1_t t_c = __riscv_vle32_v_i32m1(top_row + c, vl);
            vint32m1_t t_r = __riscv_vle32_v_i32m1(top_row + c + 1, vl);

            vint32m1_t m_l = __riscv_vle32_v_i32m1(mid_row + c - 1, vl);
            vint32m1_t m_c = __riscv_vle32_v_i32m1(mid_row + c, vl);
            vint32m1_t m_r = __riscv_vle32_v_i32m1(mid_row + c + 1, vl);

            vint32m1_t b_l = __riscv_vle32_v_i32m1(bot_row + c - 1, vl);
            vint32m1_t b_c = __riscv_vle32_v_i32m1(bot_row + c, vl);
            vint32m1_t b_r = __riscv_vle32_v_i32m1(bot_row + c + 1, vl);

            vbool32_t m_center = __riscv_vmseq_vx_i32m1_b32(m_c, target, vl);

            vint32m1_t vneighbors = vzero;
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(t_l, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(t_c, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(t_r, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(m_l, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(m_r, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(b_l, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(b_c, target, vl), vl), vl);
            vneighbors = __riscv_vadd_vv_i32m1(vneighbors, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmseq_vx_i32m1_b32(b_r, target, vl), vl), vl);

            vbool32_t m_ok = __riscv_vmsge_vx_i32m1_b32(vneighbors, min_neighbors, vl);
            vint32m1_t inc_center = __riscv_vmerge_vxm_i32m1(vzero, 1, m_center, vl);
            vint32m1_t inc_core = __riscv_vmerge_vvm_i32m1(vzero, inc_center, m_ok, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, inc_core, vl);
        }

        for (; c < cols - 1; ++c) {
            if (mid_row[c] != target) {
                continue;
            }
            int neighbors = 0;
            neighbors += (top_row[c - 1] == target);
            neighbors += (top_row[c] == target);
            neighbors += (top_row[c + 1] == target);
            neighbors += (mid_row[c - 1] == target);
            neighbors += (mid_row[c + 1] == target);
            neighbors += (bot_row[c - 1] == target);
            neighbors += (bot_row[c] == target);
            neighbors += (bot_row[c + 1] == target);
            if (neighbors >= min_neighbors) {
                ++tail_count;
            }
        }
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vres) + tail_count;
}
