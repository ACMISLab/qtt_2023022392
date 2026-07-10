/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5386
 * Dataset record id: teacher::codenet_d632b7b71cf8d82d_variant_b::grounded_direct_v1
 * sample_id: codenet_d632b7b71cf8d82d_variant_b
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
void generate_tile_mask_and_scores(const int *bases, int base_count, int rows, int cols, unsigned char *mask, int *score) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    if (total <= 0) {
        return;
    }

    for (int i = 0; i < total; ++i) {
        mask[i] = 1u;
        score[i] = 0;
    }

    mask[0] = 0u;
    if (total > 1) {
        mask[1] = 0u;
    }

    for (int bi = 0; bi < base_count; ++bi) {
        int step = bases[bi];
        if (step < 2) {
            continue;
        }

        long long start = (long long)step * (long long)step;
        if (start >= (long long)total) {
            continue;
        }

        for (long long pos = start; pos < (long long)total; pos += step) {
            mask[(int)pos] = 0u;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int nrow_offset = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += (int)mask[nrow_offset + cc];
                }
            }
            score[row_offset + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void generate_tile_mask_and_scores(const int *bases, int base_count, int rows, int cols, unsigned char *mask, int *score)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    if (total <= 0) {
        return;
    }

    for (int i = 0; i < total; ++i) {
        mask[i] = 1u;
        score[i] = 0;
    }

    mask[0] = 0u;
    if (total > 1) {
        mask[1] = 0u;
    }

    for (int bi = 0; bi < base_count; ++bi) {
        int step = bases[bi];
        if (step < 2) {
            continue;
        }

        long long start = (long long)step * (long long)step;
        if (start >= (long long)total) {
            continue;
        }

        for (long long pos = start; pos < (long long)total; pos += (long long)step) {
            mask[(int)pos] = 0u;
        }
    }

    int32_t prev_storage[cols];
    int32_t curr_storage[cols];
    int32_t next_storage[cols];
    int32_t *prev_row = prev_storage;
    int32_t *curr_row = curr_storage;
    int32_t *next_row = next_storage;

    for (int c = 0; c < cols; ++c) {
        prev_row[c] = 0;
        curr_row[c] = (int)mask[c];
    }

    if (rows > 1) {
        int off = cols;
        for (int c = 0; c < cols; ++c) {
            next_row[c] = (int)mask[off + c];
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next_row[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;

        if (cols == 1) {
            score[row_offset] = prev_row[0] + curr_row[0] + next_row[0];
        } else {
            int acc_left = prev_row[0] + curr_row[0] + next_row[0]
                         + prev_row[1] + curr_row[1] + next_row[1];
            score[row_offset] = acc_left;

            int c = 1;
            int interior = cols - 2;
            while (interior > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)interior);

                vint32m1_t p_l = __riscv_vle32_v_i32m1(prev_row + c - 1, vl);
                vint32m1_t p_m = __riscv_vle32_v_i32m1(prev_row + c, vl);
                vint32m1_t p_r = __riscv_vle32_v_i32m1(prev_row + c + 1, vl);

                vint32m1_t c_l = __riscv_vle32_v_i32m1(curr_row + c - 1, vl);
                vint32m1_t c_m = __riscv_vle32_v_i32m1(curr_row + c, vl);
                vint32m1_t c_r = __riscv_vle32_v_i32m1(curr_row + c + 1, vl);

                vint32m1_t n_l = __riscv_vle32_v_i32m1(next_row + c - 1, vl);
                vint32m1_t n_m = __riscv_vle32_v_i32m1(next_row + c, vl);
                vint32m1_t n_r = __riscv_vle32_v_i32m1(next_row + c + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n_r, vl);

                __riscv_vse32_v_i32m1((int32_t *)(score + row_offset + c), sum, vl);

                c += (int)vl;
                interior -= (int)vl;
            }

            int last = cols - 1;
            int acc_right = prev_row[last - 1] + curr_row[last - 1] + next_row[last - 1]
                          + prev_row[last] + curr_row[last] + next_row[last];
            score[row_offset + last] = acc_right;
        }

        if (r + 1 < rows) {
            int32_t *tmp = prev_row;
            prev_row = curr_row;
            curr_row = next_row;
            next_row = tmp;

            if (r + 2 < rows) {
                int src_off = (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    next_row[c] = (int)mask[src_off + c];
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    next_row[c] = 0;
                }
            }
        }
    }
}
