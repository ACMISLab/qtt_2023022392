/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0516
 * Dataset record id: teacher::codenet_0fe67734f98d81b5_variant_b::grounded_direct_v1
 * sample_id: codenet_0fe67734f98d81b5_variant_b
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
int locate_patch_perimeter_pruned(const int *matrix, int rows, int cols,
                                  const int *patch, int patch_rows, int patch_cols,
                                  int max_total_abs_error,
                                  int *out_row, int *out_col)
{
    if (matrix == 0 || patch == 0 || out_row == 0 || out_col == 0) return 0;
    if (rows <= 0 || cols <= 0 || patch_rows <= 0 || patch_cols <= 0) return 0;
    if (patch_rows > rows || patch_cols > cols || max_total_abs_error < 0) return 0;

    int patch_perimeter = 0;
    for (int pr = 0; pr < patch_rows; ++pr) {
        int pbase = pr * patch_cols;
        for (int pc = 0; pc < patch_cols; ++pc) {
            if (pr == 0 || pc == 0 || pr == patch_rows - 1 || pc == patch_cols - 1) {
                patch_perimeter += patch[pbase + pc];
            }
        }
    }

    for (int r = 0; r <= rows - patch_rows; ++r) {
        for (int c = 0; c <= cols - patch_cols; ++c) {
            int cand_perimeter = 0;
            for (int pr = 0; pr < patch_rows; ++pr) {
                int mbase = (r + pr) * cols + c;
                for (int pc = 0; pc < patch_cols; ++pc) {
                    if (pr == 0 || pc == 0 || pr == patch_rows - 1 || pc == patch_cols - 1) {
                        cand_perimeter += matrix[mbase + pc];
                    }
                }
            }

            int perimeter_diff = cand_perimeter - patch_perimeter;
            if (perimeter_diff < 0) perimeter_diff = -perimeter_diff;
            if (perimeter_diff > max_total_abs_error) {
                continue;
            }

            int total_err = 0;
            int pr = 0;
            for (; pr < patch_rows; ++pr) {
                int mbase = (r + pr) * cols + c;
                int pbase = pr * patch_cols;
                for (int pc = 0; pc < patch_cols; ++pc) {
                    int d = matrix[mbase + pc] - patch[pbase + pc];
                    if (d < 0) d = -d;
                    total_err += d;
                    if (total_err > max_total_abs_error) {
                        break;
                    }
                }
                if (total_err > max_total_abs_error) {
                    break;
                }
            }

            if (pr == patch_rows) {
                *out_row = r;
                *out_col = c;
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_patch_perimeter_pruned(const int *matrix, int rows, int cols, const int *patch, int patch_rows, int patch_cols, int max_total_abs_error, int *out_row, int *out_col)
{
    if (matrix == 0 || patch == 0 || out_row == 0 || out_col == 0) return 0;
    if (rows <= 0 || cols <= 0 || patch_rows <= 0 || patch_cols <= 0) return 0;
    if (patch_rows > rows || patch_cols > cols || max_total_abs_error < 0) return 0;

    int patch_perimeter = 0;
    for (int pr = 0; pr < patch_rows; ++pr) {
        const int *prow = patch + pr * patch_cols;
        if (pr == 0 || pr == patch_rows - 1) {
            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, 1);
            int pc = 0;
            while (pc < patch_cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(patch_cols - pc));
                vint32m1_t v = __riscv_vle32_v_i32m1(prow + pc, vl);
                acc = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
                pc += (int)vl;
            }
            int row_sum = 0;
            __riscv_vse32_v_i32m1(&row_sum, acc, 1);
            patch_perimeter += row_sum;
        } else {
            patch_perimeter += prow[0];
            if (patch_cols > 1) patch_perimeter += prow[patch_cols - 1];
        }
    }

    for (int r = 0; r <= rows - patch_rows; ++r) {
        for (int c = 0; c <= cols - patch_cols; ++c) {
            int cand_perimeter = 0;
            for (int pr = 0; pr < patch_rows; ++pr) {
                const int *mrow = matrix + (r + pr) * cols + c;
                if (pr == 0 || pr == patch_rows - 1) {
                    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, 1);
                    int pc = 0;
                    while (pc < patch_cols) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(patch_cols - pc));
                        vint32m1_t v = __riscv_vle32_v_i32m1(mrow + pc, vl);
                        acc = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
                        pc += (int)vl;
                    }
                    int row_sum = 0;
                    __riscv_vse32_v_i32m1(&row_sum, acc, 1);
                    cand_perimeter += row_sum;
                } else {
                    cand_perimeter += mrow[0];
                    if (patch_cols > 1) cand_perimeter += mrow[patch_cols - 1];
                }
            }

            int perimeter_diff = cand_perimeter - patch_perimeter;
            if (perimeter_diff < 0) perimeter_diff = -perimeter_diff;
            if (perimeter_diff > max_total_abs_error) {
                continue;
            }

            int total_err = 0;
            int pr = 0;
            for (; pr < patch_rows; ++pr) {
                const int *mrow = matrix + (r + pr) * cols + c;
                const int *prow = patch + pr * patch_cols;

                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, 1);
                int pc = 0;
                while (pc < patch_cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(patch_cols - pc));
                    vint32m1_t vm = __riscv_vle32_v_i32m1(mrow + pc, vl);
                    vint32m1_t vp = __riscv_vle32_v_i32m1(prow + pc, vl);
                    vint32m1_t vnegp = __riscv_vmul_vx_i32m1(vp, -1, vl);
                    vint32m1_t vdiff = __riscv_vadd_vv_i32m1(vm, vnegp, vl);

                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vint32m1_t vneg = __riscv_vmul_vx_i32m1(vdiff, -1, vl);
                    vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

                    acc = __riscv_vredsum_vs_i32m1_i32m1(vabs, acc, vl);
                    pc += (int)vl;
                }

                int row_err = 0;
                __riscv_vse32_v_i32m1(&row_err, acc, 1);
                total_err += row_err;
                if (total_err > max_total_abs_error) {
                    break;
                }
            }

            if (pr == patch_rows) {
                *out_row = r;
                *out_col = c;
                return 1;
            }
        }
    }

    return 0;
}
