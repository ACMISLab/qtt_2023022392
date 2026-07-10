/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4337
 * Dataset record id: teacher::codenet_a64cfa15a1100761_variant_b::grounded_direct_v1
 * sample_id: codenet_a64cfa15a1100761_variant_b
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
void pushdown_and_smooth_matrix(int *matrix, int rows, int cols, int stride)
{
    int col = 0;
    while (col < cols) {
        if (rows > 1) {
            int hold = matrix[col];
            int parent = 0;
            int child = 1;

            while (child < rows) {
                int chosen = child;
                int chosen_idx = chosen * stride + col;

                if (child + 1 < rows) {
                    int right_idx = (child + 1) * stride + col;
                    if (matrix[right_idx] > matrix[chosen_idx]) {
                        chosen = child + 1;
                        chosen_idx = right_idx;
                    }
                }

                if (hold >= matrix[chosen_idx]) {
                    break;
                }

                matrix[parent * stride + col] = matrix[chosen_idx];
                parent = chosen;
                child = parent * 2 + 1;
            }

            matrix[parent * stride + col] = hold;
        }
        col++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int r = 1;
    while (r + 1 < rows) {
        int c = 1;
        while (c + 1 < cols) {
            int center = r * stride + c;
            int sum =
                matrix[center - stride - 1] + matrix[center - stride] + matrix[center - stride + 1] +
                matrix[center - 1] + matrix[center] + matrix[center + 1] +
                matrix[center + stride - 1] + matrix[center + stride] + matrix[center + stride + 1];

            matrix[center] = sum / 9;
            c += 2;
        }
        r += 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pushdown_and_smooth_matrix(int *matrix, int rows, int cols, int stride)
{
    int col = 0;
    while (col < cols) {
        if (rows > 1) {
            int hold = matrix[col];
            int parent = 0;
            int child = 1;

            while (child < rows) {
                int chosen = child;
                int chosen_idx = chosen * stride + col;

                if (child + 1 < rows) {
                    int right_idx = (child + 1) * stride + col;
                    if (matrix[right_idx] > matrix[chosen_idx]) {
                        chosen = child + 1;
                        chosen_idx = right_idx;
                    }
                }

                if (hold >= matrix[chosen_idx]) {
                    break;
                }

                matrix[parent * stride + col] = matrix[chosen_idx];
                parent = chosen;
                child = parent * 2 + 1;
            }

            matrix[parent * stride + col] = hold;
        }
        col++;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));
    int r = 1;
    while (r + 1 < rows) {
        int count = (cols - 1) / 2;
        int i = 0;

        int *tl_base = matrix + (r - 1) * stride;
        int *tm_base = matrix + (r - 1) * stride + 1;
        int *tr_base = matrix + (r - 1) * stride + 2;
        int *ml_base = matrix + r * stride;
        int *mc_base = matrix + r * stride + 1;
        int *mr_base = matrix + r * stride + 2;
        int *bl_base = matrix + (r + 1) * stride;
        int *bm_base = matrix + (r + 1) * stride + 1;
        int *br_base = matrix + (r + 1) * stride + 2;

        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int offset = i * 2;

            vint32m1_t vtl = __riscv_vlse32_v_i32m1((const int32_t *)(tl_base + offset), byte_stride, vl);
            vint32m1_t vtm = __riscv_vlse32_v_i32m1((const int32_t *)(tm_base + offset), byte_stride, vl);
            vint32m1_t vtr = __riscv_vlse32_v_i32m1((const int32_t *)(tr_base + offset), byte_stride, vl);
            vint32m1_t vml = __riscv_vlse32_v_i32m1((const int32_t *)(ml_base + offset), byte_stride, vl);
            vint32m1_t vmc = __riscv_vlse32_v_i32m1((const int32_t *)(mc_base + offset), byte_stride, vl);
            vint32m1_t vmr = __riscv_vlse32_v_i32m1((const int32_t *)(mr_base + offset), byte_stride, vl);
            vint32m1_t vbl = __riscv_vlse32_v_i32m1((const int32_t *)(bl_base + offset), byte_stride, vl);
            vint32m1_t vbm = __riscv_vlse32_v_i32m1((const int32_t *)(bm_base + offset), byte_stride, vl);
            vint32m1_t vbr = __riscv_vlse32_v_i32m1((const int32_t *)(br_base + offset), byte_stride, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtl, vtm, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtr, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vml, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmc, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmr, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbl, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbm, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbr, vl);

            vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, 9, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(mc_base + offset), byte_stride, vout, vl);

            i += (int)vl;
        }

        r += 2;
    }
}
