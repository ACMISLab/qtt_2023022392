/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5344
 * Dataset record id: teacher::codenet_d4693d6998d3ee96_variant_b::grounded_direct_v1
 * sample_id: codenet_d4693d6998d3ee96_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int compute_top_rows_by_cross_sum(const int *matrix, int rows, int cols, int stride, int *row_score, int *top_rows, int top_k) {
    if (!matrix || !row_score || !top_rows || rows <= 0 || cols <= 0 || stride < cols || top_k <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int score = 0;
        for (int c = 0; c < cols; ++c) {
            int idx = r * stride + c;
            int local = matrix[idx];

            if (r > 0) {
                local += matrix[idx - stride];
            }
            if (r + 1 < rows) {
                local += matrix[idx + stride];
            }
            if (c > 0) {
                local += matrix[idx - 1];
            }
            if (c + 1 < cols) {
                local += matrix[idx + 1];
            }

            score += local;
        }
        row_score[r] = score;
    }

    int used = top_k < rows ? top_k : rows;
    for (int i = 0; i < used; ++i) {
        top_rows[i] = -1;
    }

    for (int r = 0; r < rows; ++r) {
        int insert_pos = -1;
        for (int i = 0; i < used; ++i) {
            if (top_rows[i] == -1 || row_score[r] > row_score[top_rows[i]]) {
                insert_pos = i;
                break;
            }
        }

        if (insert_pos >= 0) {
            for (int j = used - 1; j > insert_pos; --j) {
                top_rows[j] = top_rows[j - 1];
            }
            top_rows[insert_pos] = r;
        }
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_top_rows_by_cross_sum(const int *matrix, int rows, int cols, int stride, int *row_score, int *top_rows, int top_k)
{
    if (!matrix || !row_score || !top_rows || rows <= 0 || cols <= 0 || stride < cols || top_k <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_base = matrix + r * stride;
        const int *up_base = (r > 0) ? (row_base - stride) : (const int *)0;
        const int *down_base = (r + 1 < rows) ? (row_base + stride) : (const int *)0;
        int score = 0;

        if (cols == 1) {
            int local = row_base[0];
            if (up_base) {
                local += up_base[0];
            }
            if (down_base) {
                local += down_base[0];
            }
            score = local;
        } else {
            int local0 = row_base[0];
            if (up_base) {
                local0 += up_base[0];
            }
            if (down_base) {
                local0 += down_base[0];
            }
            local0 += row_base[1];
            score += local0;

            int interior_end = cols - 1;
            if (interior_end > 1) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(interior_end - 1));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (int c = 1; c < interior_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(row_base + c), vl);
                    vint32m1_t vsum = vcur;

                    if (up_base) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up_base + c), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (down_base) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(down_base + c), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_base + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_base + c + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
                    c += (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                score += __riscv_vmv_x_s_i32m1_i32(red);
            }

            int last = cols - 1;
            int localn = row_base[last];
            if (up_base) {
                localn += up_base[last];
            }
            if (down_base) {
                localn += down_base[last];
            }
            localn += row_base[last - 1];
            score += localn;
        }

        row_score[r] = score;
    }

    int used = top_k < rows ? top_k : rows;
    for (int i = 0; i < used; ++i) {
        top_rows[i] = -1;
    }

    for (int r = 0; r < rows; ++r) {
        int insert_pos = -1;
        for (int i = 0; i < used; ++i) {
            if (top_rows[i] == -1 || row_score[r] > row_score[top_rows[i]]) {
                insert_pos = i;
                break;
            }
        }

        if (insert_pos >= 0) {
            for (int j = used - 1; j > insert_pos; --j) {
                top_rows[j] = top_rows[j - 1];
            }
            top_rows[insert_pos] = r;
        }
    }

    return used;
}
