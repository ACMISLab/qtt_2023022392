/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3520
 * Dataset record id: teacher::codenet_8661953ca8e12cdc_variant_b::grounded_direct_v1
 * sample_id: codenet_8661953ca8e12cdc_variant_b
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
void blocked_neighborhood_sum(const int *src, int *dst, int rows, int cols, int block)
{
    if (block < 1) {
        block = 1;
    }

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block < rows ? br + block : rows;
        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block < cols ? bc + block : cols;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = src[r * cols + c];
                    if (r > 0) {
                        sum += src[(r - 1) * cols + c];
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * cols + c];
                    }
                    if (c > 0) {
                        sum += src[r * cols + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        sum += src[r * cols + (c + 1)];
                    }
                    dst[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_sum(const int *src, int *dst, int rows, int cols, int block)
{
    if (block < 1) {
        block = 1;
    }

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block < rows ? br + block : rows;
        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block < cols ? bc + block : cols;
            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;
                const int *rowp = src + row_base;
                int *dstp = dst + row_base;
                const int *upp = rowp - cols;
                const int *downp = rowp + cols;
                int has_up = r > 0;
                int has_down = r + 1 < rows;
                int c = bc;

                if (c < c_end && c == 0) {
                    int sum = rowp[0];
                    if (has_up) {
                        sum += upp[0];
                    }
                    if (has_down) {
                        sum += downp[0];
                    }
                    if (1 < cols) {
                        sum += rowp[1];
                    }
                    dstp[0] = sum;
                    c = 1;
                }

                int vec_end = c_end < (cols - 1) ? c_end : (cols - 1);
                int vec_c = c;

                while (vec_c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - vec_c));

                    vint32m1_t acc = __riscv_vle32_v_i32m1(&rowp[vec_c], vl);

                    if (has_up) {
                        vint32m1_t up = __riscv_vle32_v_i32m1(&upp[vec_c], vl);
                        acc = __riscv_vadd_vv_i32m1(acc, up, vl);
                    }
                    if (has_down) {
                        vint32m1_t down = __riscv_vle32_v_i32m1(&downp[vec_c], vl);
                        acc = __riscv_vadd_vv_i32m1(acc, down, vl);
                    }

                    vint32m1_t left = __riscv_vle32_v_i32m1(&rowp[vec_c - 1], vl);
                    vint32m1_t right = __riscv_vle32_v_i32m1(&rowp[vec_c + 1], vl);
                    acc = __riscv_vadd_vv_i32m1(acc, left, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, right, vl);

                    __riscv_vse32_v_i32m1(&dstp[vec_c], acc, vl);
                    vec_c += (int)vl;
                }

                for (c = vec_c; c < c_end; ++c) {
                    int sum = rowp[c];
                    if (has_up) {
                        sum += upp[c];
                    }
                    if (has_down) {
                        sum += downp[c];
                    }
                    if (c > 0) {
                        sum += rowp[c - 1];
                    }
                    if (c + 1 < cols) {
                        sum += rowp[c + 1];
                    }
                    dstp[c] = sum;
                }
            }
        }
    }
}
