/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4617
 * Dataset record id: teacher::codenet_b290a856a41b4bbb_variant_b::grounded_direct_v1
 * sample_id: codenet_b290a856a41b4bbb_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int remove_axis_and_box_accumulate(float *matrix, int *rows, int *cols, int remove_index, int remove_row, float *box_sum) {
    if (!matrix || !rows || !cols || !box_sum || box_sum == matrix) {
        return -1;
    }

    int old_rows = *rows;
    int old_cols = *cols;
    if (old_rows <= 0 || old_cols <= 0) {
        return -2;
    }

    int new_rows = old_rows;
    int new_cols = old_cols;

    if (remove_row) {
        if (old_rows <= 1 || remove_index < 0 || remove_index >= old_rows) {
            return -3;
        }
        new_rows = old_rows - 1;

        int dst_r = 0;
        for (int r = 0; r < old_rows; ++r) {
            if (r == remove_index) {
                continue;
            }
            for (int c = 0; c < old_cols; ++c) {
                matrix[dst_r * old_cols + c] = matrix[r * old_cols + c];
            }
            ++dst_r;
        }
    } else {
        if (old_cols <= 1 || remove_index < 0 || remove_index >= old_cols) {
            return -3;
        }
        new_cols = old_cols - 1;

        for (int r = 0; r < old_rows; ++r) {
            int src_base = r * old_cols;
            int dst_base = r * new_cols;
            for (int c = 0; c < new_cols; ++c) {
                int src_c = (c < remove_index) ? c : (c + 1);
                matrix[dst_base + c] = matrix[src_base + src_c];
            }
        }
    }

    const int tile = 8;
    for (int br = 0; br < new_rows; br += tile) {
        int r_end = br + tile;
        if (r_end > new_rows) {
            r_end = new_rows;
        }

        for (int bc = 0; bc < new_cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > new_cols) {
                c_end = new_cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < new_rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < new_cols) ? (c + 1) : c;

                    float acc = 0.0f;
                    for (int rr = r0; rr <= r1; ++rr) {
                        int base = rr * new_cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            acc += matrix[base + cc];
                        }
                    }
                    box_sum[r * new_cols + c] = acc;
                }
            }
        }
    }

    *rows = new_rows;
    *cols = new_cols;
    return new_rows * new_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remove_axis_and_box_accumulate(float *matrix, int *rows, int *cols, int remove_index, int remove_row, float *box_sum)
{
    if (!matrix || !rows || !cols || !box_sum || box_sum == matrix) {
        return -1;
    }

    int old_rows = *rows;
    int old_cols = *cols;
    if (old_rows <= 0 || old_cols <= 0) {
        return -2;
    }

    int new_rows = old_rows;
    int new_cols = old_cols;

    if (remove_row) {
        if (old_rows <= 1 || remove_index < 0 || remove_index >= old_rows) {
            return -3;
        }
        new_rows = old_rows - 1;

        int dst_r = 0;
        for (int r = 0; r < old_rows; ++r) {
            if (r == remove_index) {
                continue;
            }
            float *dst_ptr = matrix + dst_r * old_cols;
            const float *src_ptr = matrix + r * old_cols;
            int offset = 0;
            int remaining = old_cols;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src_ptr + offset, vl);
                __riscv_vse32_v_f32m1(dst_ptr + offset, v, vl);
                offset += (int)vl;
                remaining -= (int)vl;
            }
            ++dst_r;
        }
    } else {
        if (old_cols <= 1 || remove_index < 0 || remove_index >= old_cols) {
            return -3;
        }
        new_cols = old_cols - 1;

        int left_count = remove_index;
        int right_count = old_cols - remove_index - 1;

        for (int r = 0; r < old_rows; ++r) {
            float *src_row = matrix + r * old_cols;
            float *dst_row = matrix + r * new_cols;

            int offset = 0;
            int remaining = left_count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + offset, vl);
                __riscv_vse32_v_f32m1(dst_row + offset, v, vl);
                offset += (int)vl;
                remaining -= (int)vl;
            }

            offset = 0;
            remaining = right_count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + remove_index + 1 + offset, vl);
                __riscv_vse32_v_f32m1(dst_row + remove_index + offset, v, vl);
                offset += (int)vl;
                remaining -= (int)vl;
            }
        }
    }

    for (int r = 0; r < new_rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < new_rows) ? (r + 1) : r;
        float *out_row = box_sum + r * new_cols;
        const float *row0_ptr = matrix + r0 * new_cols;
        const float *row1_ptr = matrix + r * new_cols;
        const float *row2_ptr = matrix + r1 * new_cols;
        const int use_row1 = (r != r0);
        const int use_row2 = (r1 != r);

        if (new_cols == 1) {
            float acc = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                acc += matrix[rr * new_cols];
            }
            out_row[0] = acc;
            continue;
        }

        {
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            float acc = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * new_cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += matrix[base + cc];
                }
            }
            out_row[c] = acc;
        }

        if (new_cols > 2) {
            int c = 1;
            int remaining = new_cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vfloat32m1_t sum = __riscv_vle32_v_f32m1(row0_ptr + c - 1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row0_ptr + c, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row0_ptr + c + 1, vl), vl);

                if (use_row1) {
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row1_ptr + c - 1, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row1_ptr + c, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row1_ptr + c + 1, vl), vl);
                }

                if (use_row2) {
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row2_ptr + c - 1, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row2_ptr + c, vl), vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row2_ptr + c + 1, vl), vl);
                }

                __riscv_vse32_v_f32m1(out_row + c, sum, vl);
                c += (int)vl;
                remaining -= (int)vl;
            }
        }

        {
            int c = new_cols - 1;
            int c0 = c - 1;
            int c1 = c;
            float acc = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * new_cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += matrix[base + cc];
                }
            }
            out_row[c] = acc;
        }
    }

    *rows = new_rows;
    *cols = new_cols;
    return new_rows * new_cols;
}
