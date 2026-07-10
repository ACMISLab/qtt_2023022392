/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3823
 * Dataset record id: teacher::codenet_92665b68b6a1b791_variant_b::grounded_direct_v1
 * sample_id: codenet_92665b68b6a1b791_variant_b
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
void accumulate_neighborhood_if_pending(int rows, int cols, const int *src, int *dst, int *pending_count)
{
    int r = 0;

    if (*pending_count > 0)
    {
        while (r < rows)
        {
            int c = 0;
            while (c < cols)
            {
                if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1)
                {
                    dst[r * cols + c] = src[r * cols + c];
                }
                else
                {
                    int sum = 0;
                    int rr = r - 1;
                    while (rr <= r + 1)
                    {
                        int cc = c - 1;
                        while (cc <= c + 1)
                        {
                            sum += src[rr * cols + cc];
                            cc++;
                        }
                        rr++;
                    }
                    dst[r * cols + c] = sum;
                }
                c++;
            }
            r++;
        }

        *pending_count = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighborhood_if_pending(int rows, int cols, const int *src, int *dst, int *pending_count)
{
    if (*pending_count <= 0)
    {
        return;
    }

    for (int r = 0; r < rows; ++r)
    {
        int row_base = r * cols;

        if (r == 0 || r == rows - 1 || cols <= 2)
        {
            int c = 0;
            while (c < cols)
            {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + row_base + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + c), v, vl);
                c += (int)vl;
            }
            continue;
        }

        dst[row_base] = src[row_base];
        dst[row_base + (cols - 1)] = src[row_base + (cols - 1)];

        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;
        int *out_row = dst + row_base;

        int c = 1;
        while (c < cols - 1)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);

            vint32m1_t sum_a = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, a2, vl);
            vint32m1_t sum_b = __riscv_vadd_vv_i32m1(b0, b1, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, b2, vl);
            vint32m1_t sum_d = __riscv_vadd_vv_i32m1(d0, d1, vl);
            sum_d = __riscv_vadd_vv_i32m1(sum_d, d2, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(sum_a, sum_b, vl);
            sum = __riscv_vadd_vv_i32m1(sum, sum_d, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);
            c += (int)vl;
        }
    }

    *pending_count = 0;
}
