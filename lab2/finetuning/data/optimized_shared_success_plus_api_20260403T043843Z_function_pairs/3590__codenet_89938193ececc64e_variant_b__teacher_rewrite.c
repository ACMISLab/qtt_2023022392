/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3590
 * Dataset record id: teacher::codenet_89938193ececc64e_variant_b::grounded_direct_v1
 * sample_id: codenet_89938193ececc64e_variant_b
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
int decode_and_validate_blocks(const int *coded, int coded_stride,
                               int *decoded, int decoded_stride,
                               const int *reference, int reference_stride,
                               int rows, int cols,
                               int block_h, int block_w)
{
    if (!coded || !decoded || !reference) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (coded_stride < cols || decoded_stride < cols || reference_stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int d_row = r * decoded_stride;
        int c_row = r * coded_stride;
        for (int c = 0; c < cols; ++c) {
            int left = (c > 0) ? decoded[d_row + c - 1] : 0;
            int up = (r > 0) ? decoded[(r - 1) * decoded_stride + c] : 0;
            int predictor = (left + up) / 2;
            decoded[d_row + c] = coded[c_row + c] + predictor;
        }
    }

    int bad_blocks = 0;
    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            long long block_abs_diff = 0;
            for (int r = br; r < r_end; ++r) {
                int d_row = r * decoded_stride;
                int ref_row = r * reference_stride;
                for (int c = bc; c < c_end; ++c) {
                    int diff = decoded[d_row + c] - reference[ref_row + c];
                    if (diff < 0) diff = -diff;
                    block_abs_diff += diff;
                }
            }

            if (block_abs_diff != 0) {
                ++bad_blocks;
            }
        }
    }

    return bad_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_and_validate_blocks(const int *coded, int coded_stride, int *decoded, int decoded_stride, const int *reference, int reference_stride, int rows, int cols, int block_h, int block_w)
{
    if (!coded || !decoded || !reference) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (coded_stride < cols || decoded_stride < cols || reference_stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int d_row = r * decoded_stride;
        int c_row = r * coded_stride;
        for (int c = 0; c < cols; ++c) {
            int left = (c > 0) ? decoded[d_row + c - 1] : 0;
            int up = (r > 0) ? decoded[(r - 1) * decoded_stride + c] : 0;
            int predictor = (left + up) / 2;
            decoded[d_row + c] = coded[c_row + c] + predictor;
        }
    }

    int bad_blocks = 0;
    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(c_end - bc));
            vint32m1_t vor_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int r = br; r < r_end; ++r) {
                int d_row = r * decoded_stride;
                int ref_row = r * reference_stride;
                int c = bc;

                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v_dec = __riscv_vle32_v_i32m1((const int32_t *)&decoded[d_row + c], vl);
                    vint32m1_t v_ref = __riscv_vle32_v_i32m1((const int32_t *)&reference[ref_row + c], vl);
                    vint32m1_t v_diff = __riscv_vsub_vv_i32m1(v_dec, v_ref, vl);
                    vor_acc = __riscv_vor_vv_i32m1(vor_acc, v_diff, vl);
                    c += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredor_vs_i32m1_i32m1(vor_acc, vzero, vlmax);
            if (__riscv_vmv_x_s_i32m1_i32(vred) != 0) {
                ++bad_blocks;
            }
        }
    }

    return bad_blocks;
}
