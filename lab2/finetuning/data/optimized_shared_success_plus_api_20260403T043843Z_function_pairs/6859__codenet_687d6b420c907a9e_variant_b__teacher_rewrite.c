/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6859
 * Dataset record id: teacher::codenet_687d6b420c907a9e_variant_b::grounded_direct_v1
 * sample_id: codenet_687d6b420c907a9e_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int accumulate_cross_neighbors(const int *matrix, int rows, int cols, int *out)
{
    int r = 0;
    int written = 0;
    while (r < rows)
    {
        int c = 0;
        while (c < cols)
        {
            int idx = r * cols + c;
            int sum = matrix[idx];
            if (r > 0)
            {
                sum += matrix[(r - 1) * cols + c];
            }
            if (r + 1 < rows)
            {
                sum += matrix[(r + 1) * cols + c];
            }
            if (c > 0)
            {
                sum += matrix[r * cols + (c - 1)];
            }
            if (c + 1 < cols)
            {
                sum += matrix[r * cols + (c + 1)];
            }
            out[idx] = sum;
            written++;
            c++;
        }
        r++;
    }
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_cross_neighbors(const int *matrix, int rows, int cols, int *out)
{
    int written = 0;
    int r = 0;
    while (r < rows)
    {
        const int *cur = matrix + r * cols;
        const int *up = (r > 0) ? (matrix + (r - 1) * cols) : (const int *)0;
        const int *down = (r + 1 < rows) ? (matrix + (r + 1) * cols) : (const int *)0;
        int *out_row = out + r * cols;

        if (cols > 0)
        {
            int sum0 = cur[0];
            if (up)
                sum0 += up[0];
            if (down)
                sum0 += down[0];
            if (cols > 1)
                sum0 += cur[1];
            out_row[0] = sum0;
            written++;
        }

        if (cols > 2)
        {
            int c = 1;
            const int end = cols - 1;
            while (c < end)
            {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(cur + c), vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(cur + c - 1), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(cur + c + 1), vl);

                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                if (up)
                {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (down)
                {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);
                c += (int)vl;
                written += (int)vl;
            }
        }

        if (cols > 1)
        {
            int last = cols - 1;
            int sum_last = cur[last];
            if (up)
                sum_last += up[last];
            if (down)
                sum_last += down[last];
            sum_last += cur[last - 1];
            out_row[last] = sum_last;
            written++;
        }

        r++;
    }

    return written;
}
