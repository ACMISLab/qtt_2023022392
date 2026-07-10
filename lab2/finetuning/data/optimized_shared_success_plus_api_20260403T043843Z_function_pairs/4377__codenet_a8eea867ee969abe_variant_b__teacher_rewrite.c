/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4377
 * Dataset record id: teacher::codenet_a8eea867ee969abe_variant_b::grounded_direct_v1
 * sample_id: codenet_a8eea867ee969abe_variant_b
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
void zero_echo_block_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0)
        return;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            int block_r0 = (r / 2) * 2;
            int block_c0 = (c / 2) * 2;
            int block_r1 = block_r0 + 2;
            int block_c1 = block_c0 + 2;
            if (block_r1 > rows)
                block_r1 = rows;
            if (block_c1 > cols)
                block_c1 = cols;

            int acc = 0;
            for (int br = block_r0; br < block_r1; ++br) {
                const int *p = src + br * cols + block_c0;
                for (int bc = block_c0; bc < block_c1; ++bc) {
                    acc += p[bc - block_c0];
                }
            }

            int cur = src[r * cols + c];
            dst[r * cols + c] = acc - cur;

            if (cur == 0 && c + 1 < cols) {
                dst[r * cols + c + 1] = 0;
                c += 2;
            } else {
                c += 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void zero_echo_block_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0)
        return;

    for (int block_r0 = 0; block_r0 < rows; block_r0 += 2) {
        int block_r1 = block_r0 + 2;
        if (block_r1 > rows)
            block_r1 = rows;

        int acc_row[cols];
        for (int block_c0 = 0; block_c0 < cols; block_c0 += 2) {
            int block_c1 = block_c0 + 2;
            if (block_c1 > cols)
                block_c1 = cols;

            int acc = 0;
            int width = block_c1 - block_c0;
            for (int br = block_r0; br < block_r1; ++br) {
                const int *p = src + br * cols + block_c0;
                if (width == 2) {
                    acc += p[0] + p[1];
                } else {
                    acc += p[0];
                }
            }

            acc_row[block_c0] = acc;
            if (block_c0 + 1 < cols)
                acc_row[block_c0 + 1] = acc;
        }

        for (int r = block_r0; r < block_r1; ++r) {
            const int *src_row = src + r * cols;
            int *dst_row = dst + r * cols;

            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(acc_row + c), vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
                vint32m1_t vres = __riscv_vsub_vv_i32m1(vacc, vsrc, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vres, vl);
                c += (int)vl;
            }

            for (int c = 0; c < cols; ) {
                int cur = src_row[c];
                if (cur == 0 && c + 1 < cols) {
                    dst_row[c + 1] = 0;
                    c += 2;
                } else {
                    c += 1;
                }
            }
        }
    }
}
