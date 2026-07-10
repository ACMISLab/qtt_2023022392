/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6999
 * Dataset record id: teacher::codenet_a57cb16760d3ba47_variant_b::grounded_direct_v1
 * sample_id: codenet_a57cb16760d3ba47_variant_b
 * split: val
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
int pivot_block_neighborhood_score(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_score) {
    if (!matrix || !block_score || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int pivot = matrix[(rows - 1) * cols + (cols - 1)];
    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;

    for (int br = 0; br < out_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < out_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int score = 0;

            for (int r = r0; r < r1; ++r) {
                int row_base = r * cols;
                for (int c = c0; c < c1; ++c) {
                    int idx = row_base + c;
                    int v = matrix[idx];

                    if (v <= pivot) {
                        int up = (r > 0) ? matrix[idx - cols] : v;
                        int left = (c > 0) ? matrix[idx - 1] : v;
                        int diag = (r > 0 && c > 0) ? matrix[idx - cols - 1] : v;
                        score += v + up + left - diag;
                    } else {
                        score -= (v - pivot);
                    }
                }
            }

            block_score[br * out_cols + bc] = score;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivot_block_neighborhood_score(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_score)
{
    if (!matrix || !block_score || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int pivot = matrix[(rows - 1) * cols + (cols - 1)];
    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;

    for (int br = 0; br < out_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < out_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int score = 0;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(c1 - c0));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = r0; r < r1; ++r) {
                int row_base = r * cols;
                int c = c0;

                if (c == 0) {
                    int idx0 = row_base;
                    int v0 = matrix[idx0];
                    if (v0 <= pivot) {
                        int up0 = (r > 0) ? matrix[idx0 - cols] : v0;
                        score += v0 + up0;
                    } else {
                        score += pivot - v0;
                    }
                    c = 1;
                }

                while (c < c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c));

                    const int32_t *cur_ptr = (const int32_t *)(matrix + row_base + c);
                    vint32m1_t v = __riscv_vle32_v_i32m1(cur_ptr, vl);

                    vbool32_t m_le_pivot = __riscv_vmsle_vx_i32m1_b32(v, pivot, vl);

                    vint32m1_t up;
                    vint32m1_t diag;
                    if (r > 0) {
                        const int32_t *up_ptr = (const int32_t *)(matrix + row_base - cols + c);
                        up = __riscv_vle32_v_i32m1(up_ptr, vl);
                        const int32_t *diag_ptr = (const int32_t *)(matrix + row_base - cols + c - 1);
                        diag = __riscv_vle32_v_i32m1(diag_ptr, vl);
                    } else {
                        up = v;
                        diag = v;
                    }

                    const int32_t *left_ptr = (const int32_t *)(matrix + row_base + c - 1);
                    vint32m1_t left = __riscv_vle32_v_i32m1(left_ptr, vl);

                    vint32m1_t t = __riscv_vadd_vv_i32m1(v, up, vl);
                    t = __riscv_vadd_vv_i32m1(t, left, vl);
                    vint32m1_t term_if = __riscv_vsub_vv_i32m1(t, diag, vl);

                    vint32m1_t pivot_vec = __riscv_vmv_v_x_i32m1(pivot, vl);
                    vint32m1_t term_else = __riscv_vsub_vv_i32m1(pivot_vec, v, vl);

                    vint32m1_t term = __riscv_vmerge_vvm_i32m1(term_else, term_if, m_le_pivot, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, term, vl);

                    c += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            score += __riscv_vmv_x_s_i32m1_i32(vsum);

            block_score[br * out_cols + bc] = score;
        }
    }

    return out_rows * out_cols;
}
