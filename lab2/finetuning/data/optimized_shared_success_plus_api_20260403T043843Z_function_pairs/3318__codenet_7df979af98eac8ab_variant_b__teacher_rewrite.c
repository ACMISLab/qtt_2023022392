/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3318
 * Dataset record id: teacher::codenet_7df979af98eac8ab_variant_b::grounded_direct_v1
 * sample_id: codenet_7df979af98eac8ab_variant_b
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
int build_conflict_heatmap(int n, int block, const int mat[n][n], int heat[n][n]) {
    if (n <= 0 || block <= 0 || mat == 0 || heat == 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int value = mat[i][j];
            int row_conflicts = 0;
            int col_conflicts = 0;

            for (int x = 0; x < n; ++x) {
                if (x != j && mat[i][x] == value) {
                    row_conflicts++;
                }
                if (x != i && mat[x][j] == value) {
                    col_conflicts++;
                }
            }

            int box_conflicts = 0;
            int box_i = (i / block) * block;
            int box_j = (j / block) * block;
            for (int r = box_i; r < box_i + block && r < n; ++r) {
                for (int c = box_j; c < box_j + block && c < n; ++c) {
                    if ((r != i || c != j) && mat[r][c] == value) {
                        box_conflicts++;
                    }
                }
            }

            int neighbor_sum = 0;
            int neighbor_count = 0;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= n) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= n || (di == 0 && dj == 0)) {
                        continue;
                    }
                    neighbor_sum += mat[r][c];
                    neighbor_count++;
                }
            }

            int neighbor_avg = (neighbor_count > 0) ? (neighbor_sum / neighbor_count) : value;
            int deviation = value - neighbor_avg;
            if (deviation < 0) {
                deviation = -deviation;
            }

            heat[i][j] = row_conflicts * 3 + col_conflicts * 3 + box_conflicts * 5 + deviation;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_conflict_heatmap(int n, int block, const int mat[n][n], int heat[n][n])
{
    if (n <= 0 || block <= 0 || mat == 0 || heat == 0) {
        return -1;
    }

    ptrdiff_t col_byte_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int i = 0; i < n; ++i) {
        const int *row_base = mat[i];
        for (int j = 0; j < n; ++j) {
            int value = mat[i][j];
            vint32m1_t vacc_row = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int x = 0; x < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - x));
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row_base + x), vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vrow, value, vl);
                vint32m1_t vflags = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                vacc_row = __riscv_vadd_vv_i32m1(vacc_row, vflags, vl);
                x += (int)vl;
            }
            vint32m1_t red_row = __riscv_vredsum_vs_i32m1_i32m1(vacc_row, vzero, vlmax);
            int32_t row_cnt;
            __riscv_vse32_v_i32m1(&row_cnt, red_row, 1);
            int row_conflicts = (int)row_cnt - 1;

            vint32m1_t vacc_col = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int x = 0; x < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - x));
                vint32m1_t vcol = __riscv_vlse32_v_i32m1((const int32_t *)(&mat[x][j]), col_byte_stride, vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vcol, value, vl);
                vint32m1_t vflags = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                vacc_col = __riscv_vadd_vv_i32m1(vacc_col, vflags, vl);
                x += (int)vl;
            }
            vint32m1_t red_col = __riscv_vredsum_vs_i32m1_i32m1(vacc_col, vzero, vlmax);
            int32_t col_cnt;
            __riscv_vse32_v_i32m1(&col_cnt, red_col, 1);
            int col_conflicts = (int)col_cnt - 1;

            int box_conflicts = 0;
            int box_i = (i / block) * block;
            int box_j = (j / block) * block;
            for (int r = box_i; r < box_i + block && r < n; ++r) {
                for (int c = box_j; c < box_j + block && c < n; ++c) {
                    if (mat[r][c] == value) {
                        box_conflicts++;
                    }
                }
            }
            box_conflicts -= 1;

            int neighbor_sum = 0;
            int neighbor_count = 0;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= n) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= n || (di == 0 && dj == 0)) {
                        continue;
                    }
                    neighbor_sum += mat[r][c];
                    neighbor_count++;
                }
            }

            int neighbor_avg = (neighbor_count > 0) ? (neighbor_sum / neighbor_count) : value;
            int deviation = value - neighbor_avg;
            if (deviation < 0) {
                deviation = -deviation;
            }

            heat[i][j] = row_conflicts * 3 + col_conflicts * 3 + box_conflicts * 5 + deviation;
        }
    }

    return 0;
}
