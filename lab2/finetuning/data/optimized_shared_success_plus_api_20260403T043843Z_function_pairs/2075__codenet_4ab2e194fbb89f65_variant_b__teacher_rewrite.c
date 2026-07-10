/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2075
 * Dataset record id: teacher::codenet_4ab2e194fbb89f65_variant_b::grounded_direct_v1
 * sample_id: codenet_4ab2e194fbb89f65_variant_b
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
void matrix_block_merge_smooth(const int *src, int rows, int cols, int block_width, int *work, int *dst) {
    int r, b, k, c;

    if (src == 0 || work == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_width <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (b = 0; b < cols; b += block_width) {
            int len = cols - b;
            int left = 0;
            int right;

            if (len > block_width) {
                len = block_width;
            }

            for (k = 0; k < len; ++k) {
                work[k] = src[row_base + b + k];
            }

            right = len - 1;
            for (k = 0; k < len; ++k) {
                if (work[left] >= work[right]) {
                    dst[row_base + b + k] = work[left];
                    ++left;
                } else {
                    dst[row_base + b + k] = work[right];
                    --right;
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        int up_base = (r - 1) * cols;
        int down_base = (r + 1) * cols;

        for (c = 1; c < cols - 1; ++c) {
            int center = dst[row_base + c];
            int cross = dst[row_base + c - 1] + dst[row_base + c + 1]
                      + dst[up_base + c] + dst[down_base + c];
            work[c] = (center * 2 + cross) / 6;
        }

        for (c = 1; c < cols - 1; ++c) {
            dst[row_base + c] = work[c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_block_merge_smooth(const int *src, int rows, int cols, int block_width, int *work, int *dst)
{
    int r, b, k, c;

    if (src == 0 || work == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_width <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (b = 0; b < cols; b += block_width) {
            int len = cols - b;
            int left = 0;
            int right;

            if (len > block_width) {
                len = block_width;
            }

            k = 0;
            while (k < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - k));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + row_base + b + k), vl);
                __riscv_vse32_v_i32m1((int32_t *)(work + k), vsrc, vl);
                k += (int)vl;
            }

            right = len - 1;
            for (k = 0; k < len; ++k) {
                if (work[left] >= work[right]) {
                    dst[row_base + b + k] = work[left];
                    ++left;
                } else {
                    dst[row_base + b + k] = work[right];
                    --right;
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        int up_base = (r - 1) * cols;
        int down_base = (r + 1) * cols;

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(dst + row_base + c - 1), vl);
            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(dst + row_base + c), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(dst + row_base + c + 1), vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(dst + up_base + c), vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(dst + down_base + c), vl);

            vint32m1_t vsum_lr = __riscv_vadd_vv_i32m1(vleft, vright, vl);
            vint32m1_t vsum_ud = __riscv_vadd_vv_i32m1(vup, vdown, vl);
            vint32m1_t vcross = __riscv_vadd_vv_i32m1(vsum_lr, vsum_ud, vl);
            vint32m1_t vcenter2 = __riscv_vmul_vx_i32m1(vcenter, 2, vl);
            vint32m1_t vnum = __riscv_vadd_vv_i32m1(vcenter2, vcross, vl);
            vint32m1_t vout = __riscv_vdiv_vx_i32m1(vnum, 6, vl);

            __riscv_vse32_v_i32m1((int32_t *)(work + c), vout, vl);
            c += (int)vl;
        }

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)(work + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + c), vout, vl);
            c += (int)vl;
        }
    }
}
