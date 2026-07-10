/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1422
 * Dataset record id: teacher::codenet_32f4f65f8dea6ee4_variant_b::grounded_direct_v1
 * sample_id: codenet_32f4f65f8dea6ee4_variant_b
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
int guided_matrix_lookup_and_accumulate(int rows, int cols,
                                        const int matrix[rows][cols],
                                        int target,
                                        int window,
                                        long long *path_sum)
{
    int r = 0;
    int c = cols - 1;
    long long sum = 0;

    if (rows <= 0 || cols <= 0 || window < 0 || path_sum == 0)
        return 0;

    while (r < rows && c >= 0)
    {
        int r_start = r - window;
        int r_end = r + window;
        int c_start = c - window;
        int c_end = c + window;
        int rr;

        if (r_start < 0)
            r_start = 0;
        if (r_end >= rows)
            r_end = rows - 1;
        if (c_start < 0)
            c_start = 0;
        if (c_end >= cols)
            c_end = cols - 1;

        rr = r_start;
        while (rr <= r_end)
        {
            int cc = c_start;
            const int *row_ptr = matrix[rr];
            while (cc <= c_end)
            {
                sum += row_ptr[cc];
                cc++;
            }
            rr++;
        }

        if (target < matrix[r][c])
            c--;
        else if (target == matrix[r][c])
        {
            *path_sum = sum;
            return 1;
        }
        else
            r++;
    }

    *path_sum = sum;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int guided_matrix_lookup_and_accumulate(int rows, int cols, const int matrix[rows][cols], int target, int window, long long *path_sum)
{
    int r = 0;
    int c = cols - 1;
    long long sum = 0;

    if (rows <= 0 || cols <= 0 || window < 0 || path_sum == 0)
        return 0;

    while (r < rows && c >= 0)
    {
        int r_start = r - window;
        int r_end = r + window;
        int c_start = c - window;
        int c_end = c + window;

        if (r_start < 0)
            r_start = 0;
        if (r_end >= rows)
            r_end = rows - 1;
        if (c_start < 0)
            c_start = 0;
        if (c_end >= cols)
            c_end = cols - 1;

        for (int rr = r_start; rr <= r_end; rr++)
        {
            const int *ptr = matrix[rr] + c_start;
            size_t remaining = (size_t)(c_end - c_start + 1);
            size_t vlmax = __riscv_vsetvl_e32m1(remaining);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            while (remaining)
            {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)ptr, vl);
                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                ptr += vl;
                remaining -= vl;
            }

            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
            sum += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        }

        if (target < matrix[r][c])
            c--;
        else if (target == matrix[r][c])
        {
            *path_sum = sum;
            return 1;
        }
        else
            r++;
    }

    *path_sum = sum;
    return 0;
}
