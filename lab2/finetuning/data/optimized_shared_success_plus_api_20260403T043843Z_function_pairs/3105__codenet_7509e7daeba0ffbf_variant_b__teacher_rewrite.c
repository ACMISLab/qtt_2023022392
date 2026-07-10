/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3105
 * Dataset record id: teacher::codenet_7509e7daeba0ffbf_variant_b::grounded_direct_v1
 * sample_id: codenet_7509e7daeba0ffbf_variant_b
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
int weighted_neighborhood_filter(const int *matrix, int rows, int cols, int radius, int *row_count, int *filtered)
{
    if (matrix == 0 || row_count == 0 || filtered == 0 || rows <= 0 || cols <= 0 || radius < 0)
    {
        return 0;
    }

    int r = 0;
    int nonzero_total = 0;
    while (r < rows)
    {
        int c = 0;
        int count = 0;
        const int *row_ptr = matrix + r * cols;
        while (c < cols)
        {
            if (row_ptr[c] != 0)
            {
                count++;
            }
            c++;
        }
        row_count[r] = count;
        nonzero_total += count;
        r++;
    }

    r = 0;
    while (r < rows)
    {
        int c = 0;
        while (c < cols)
        {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long sum = 0;
            int area = 0;
            int rr = r0;
            while (rr <= r1)
            {
                const int *nb_row = matrix + rr * cols;
                int cc = c0;
                while (cc <= c1)
                {
                    sum += nb_row[cc];
                    area++;
                    cc++;
                }
                rr++;
            }

            filtered[r * cols + c] = (int)((sum * (row_count[r] + 1)) / area);
            c++;
        }
        r++;
    }

    return nonzero_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_neighborhood_filter(const int *matrix, int rows, int cols, int radius, int *row_count, int *filtered)
{
    if (matrix == 0 || row_count == 0 || filtered == 0 || rows <= 0 || cols <= 0 || radius < 0)
    {
        return 0;
    }

    int nonzero_total = 0;
    for (int r = 0; r < rows; r++) {
        const int *row_ptr = matrix + r * cols;
        int count = 0;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            count += (int)__riscv_vcpop_m_b32(mnz, vl);
            c += (int)vl;
        }
        row_count[r] = count;
        nonzero_total += count;
    }

    for (int r = 0; r < rows; r++)
    {
        int row_weight = row_count[r] + 1;
        int out_base = r * cols;
        for (int c = 0; c < cols; c++)
        {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int width = c1 - c0 + 1;
            int height = r1 - r0 + 1;
            int area = width * height;

            size_t vlacc = __riscv_vsetvl_e64m2((size_t)width);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlacc);
            for (int rr = r0; rr <= r1; rr++) {
                const int *p = matrix + rr * cols + c0;
                int remaining = width;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vx_i64m2(v, 0, vl), vl);
                    p += (int)vl;
                    remaining -= (int)vl;
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlacc);
            long sum = (long)__riscv_vmv_x_s_i64m1_i64(vres);

            filtered[out_base + c] = (int)((sum * (long)row_weight) / (long)area);
        }
    }

    return nonzero_total;
}
