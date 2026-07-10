/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5204
 * Dataset record id: teacher::codenet_ce26c1f2c21f01f2_variant_b::grounded_direct_v1
 * sample_id: codenet_ce26c1f2c21f01f2_variant_b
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
int compute_local_repeat_map(int rows, int cols, const int matrix[rows][cols], int out[rows][cols])
{
    int r, c, dr, dc, i, j;
    int repeated_cells = 0;

    for (r = 0; r < rows; r++) {
        for (c = 0; c < cols; c++) {
            out[r][c] = 0;
        }
    }

    for (r = 1; r + 1 < rows; r++) {
        for (c = 1; c + 1 < cols; c++) {
            int patch[9];
            int idx = 0;
            int sum = 0;
            int has_repeat = 0;

            for (dr = -1; dr <= 1; dr++) {
                for (dc = -1; dc <= 1; dc++) {
                    patch[idx] = matrix[r + dr][c + dc];
                    sum += patch[idx];
                    idx++;
                }
            }

            for (i = 0; i < 9; i++) {
                int current = patch[i];
                for (j = i + 1; j < 9; j++) {
                    if (current == patch[j]) {
                        has_repeat = 1;
                        goto repeat_check_done;
                    }
                }
            }

repeat_check_done:
            if (has_repeat) {
                out[r][c] = sum - matrix[r][c];
                repeated_cells++;
            } else {
                out[r][c] = sum + matrix[r][c];
            }
        }
    }

    return repeated_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_local_repeat_map(int rows, int cols, const int matrix[rows][cols], int out[rows][cols])
{
    int r, c;
    int repeated_cells = 0;

    for (r = 0; r < rows; r++) {
        c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&out[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    for (r = 1; r + 1 < rows; r++) {
        c = 1;
        while (c + 1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *row_m1 = &matrix[r - 1][0];
            const int *row_0 = &matrix[r][0];
            const int *row_p1 = &matrix[r + 1][0];

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            vint32m1_t top = __riscv_vadd_vv_i32m1(v00, v01, vl);
            top = __riscv_vadd_vv_i32m1(top, v02, vl);
            vint32m1_t mid = __riscv_vadd_vv_i32m1(v10, v11, vl);
            mid = __riscv_vadd_vv_i32m1(mid, v12, vl);
            vint32m1_t bot = __riscv_vadd_vv_i32m1(v20, v21, vl);
            bot = __riscv_vadd_vv_i32m1(bot, v22, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(top, mid, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot, vl);

            vint32m1_t out_base = __riscv_vadd_vv_i32m1(sum, v11, vl);
            vbool32_t rep = __riscv_vmseq_vv_i32m1_b32(v00, v01, vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v02, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v10, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v11, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v12, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v20, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v00, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v02, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v10, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v11, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v12, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v20, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v01, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v02, v10, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v02, v11, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v02, v12, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v02, v20, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v02, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v02, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v10, v11, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v10, v12, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v10, v20, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v10, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v10, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v11, v12, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v11, v20, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v11, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v11, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v12, v20, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v12, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v12, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v20, v21, vl), vl);
            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v20, v22, vl), vl);

            rep = __riscv_vmor_mm_b32(rep, __riscv_vmseq_vv_i32m1_b32(v21, v22, vl), vl);

            vint32m1_t v2center = __riscv_vadd_vv_i32m1(v11, v11, vl);
            vint32m1_t out_final = __riscv_vsub_vv_i32m1_m(rep, out_base, v2center, vl);
            __riscv_vse32_v_i32m1(&out[r][c], out_final, vl);
            repeated_cells += (int)__riscv_vcpop_m_b32(rep, vl);

            c += (int)vl;
        }
    }

    return repeated_cells;
}
