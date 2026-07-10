/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3955
 * Dataset record id: teacher::codenet_96f7ee1bbf243604_variant_b::grounded_direct_v1
 * sample_id: codenet_96f7ee1bbf243604_variant_b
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
void reorder_rows_and_blur5(const int *input, int *output, int *work, int rows, int cols, int block_width)
{
    int r, c, i, j, b;

    if (!input || !output || !work || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_width <= 0) {
        block_width = 1;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            output[r * cols + c] = input[r * cols + c];
        }
    }

    for (i = 0; i < rows - 1; ++i) {
        int min_row = i;
        long long min_score = 0;

        for (b = 0; b < cols; b += block_width) {
            int end = b + block_width;
            long long block_sum = 0;
            if (end > cols) {
                end = cols;
            }
            for (c = b; c < end; ++c) {
                block_sum += output[i * cols + c];
            }
            if (block_sum < 0) {
                block_sum = -block_sum;
            }
            min_score += block_sum;
        }

        for (j = i + 1; j < rows; ++j) {
            long long score = 0;
            for (b = 0; b < cols; b += block_width) {
                int end = b + block_width;
                long long block_sum = 0;
                if (end > cols) {
                    end = cols;
                }
                for (c = b; c < end; ++c) {
                    block_sum += output[j * cols + c];
                }
                if (block_sum < 0) {
                    block_sum = -block_sum;
                }
                score += block_sum;
            }
            if (score < min_score) {
                min_score = score;
                min_row = j;
            }
        }

        if (min_row != i) {
            for (c = 0; c < cols; ++c) {
                int tmp = output[i * cols + c];
                output[i * cols + c] = output[min_row * cols + c];
                output[min_row * cols + c] = tmp;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            work[r * cols + c] = output[r * cols + c];
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (r = 1; r < rows - 1; ++r) {
            for (c = 1; c < cols - 1; ++c) {
                int center = work[r * cols + c];
                int up = work[(r - 1) * cols + c];
                int down = work[(r + 1) * cols + c];
                int left = work[r * cols + (c - 1)];
                int right = work[r * cols + (c + 1)];
                output[r * cols + c] = (center + up + down + left + right) / 5;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_rows_and_blur5(const int *input, int *output, int *work, int rows, int cols, int block_width)
{
    if (!input || !output || !work || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_width <= 0) {
        block_width = 1;
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + idx), vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + idx), v, vl);
            idx += (int)vl;
        }
    }

    long long *scores = (long long *)malloc((size_t)rows * sizeof(long long));
    if (scores) {
        for (int r = 0; r < rows; ++r) {
            scores[r] = score_row_blocks_scalar(output + r * cols, cols, block_width);
        }

        for (int i = 0; i < rows - 1; ++i) {
            int min_row = i;
            long long min_score = scores[i];

            for (int j = i + 1; j < rows; ++j) {
                long long s = scores[j];
                if (s < min_score) {
                    min_score = s;
                    min_row = j;
                }
            }

            if (min_row != i) {
                long long tmp_score = scores[i];
                scores[i] = scores[min_row];
                scores[min_row] = tmp_score;

                int rem = cols;
                int *pa = output + i * cols;
                int *pb = output + min_row * cols;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)pa, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)pb, vl);
                    __riscv_vse32_v_i32m1((int32_t *)pa, vb, vl);
                    __riscv_vse32_v_i32m1((int32_t *)pb, va, vl);
                    pa += (int)vl;
                    pb += (int)vl;
                    rem -= (int)vl;
                }
            }
        }

        free(scores);
    } else {
        for (int i = 0; i < rows - 1; ++i) {
            int min_row = i;
            long long min_score = score_row_blocks_scalar(output + i * cols, cols, block_width);

            for (int j = i + 1; j < rows; ++j) {
                long long s = score_row_blocks_scalar(output + j * cols, cols, block_width);
                if (s < min_score) {
                    min_score = s;
                    min_row = j;
                }
            }

            if (min_row != i) {
                int rem = cols;
                int *pa = output + i * cols;
                int *pb = output + min_row * cols;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)pa, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)pb, vl);
                    __riscv_vse32_v_i32m1((int32_t *)pa, vb, vl);
                    __riscv_vse32_v_i32m1((int32_t *)pb, va, vl);
                    pa += (int)vl;
                    pb += (int)vl;
                    rem -= (int)vl;
                }
            }
        }
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(output + idx), vl);
            __riscv_vse32_v_i32m1((int32_t *)(work + idx), v, vl);
            idx += (int)vl;
        }
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const int *p_center = work + r * cols + c;
                const int *p_up = work + (r - 1) * cols + c;
                const int *p_down = work + (r + 1) * cols + c;
                const int *p_left = work + r * cols + (c - 1);
                const int *p_right = work + r * cols + (c + 1);

                vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)p_center, vl);
                vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)p_up, vl);
                vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)p_down, vl);
                vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)p_left, vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)p_right, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v_down, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v_left, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v_right, vl);

                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, 5, vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + r * cols + c), vout, vl);

                c += (int)vl;
            }
        }
    }
}
