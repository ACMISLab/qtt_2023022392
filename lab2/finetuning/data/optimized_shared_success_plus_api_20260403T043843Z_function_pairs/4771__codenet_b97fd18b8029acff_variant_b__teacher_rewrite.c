/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4771
 * Dataset record id: teacher::codenet_b97fd18b8029acff_variant_b::grounded_direct_v1
 * sample_id: codenet_b97fd18b8029acff_variant_b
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
int rowwise_insertion_window_sum(const int *matrix, int rows, int cols, int target, int radius, int *insert_idx, int *window_sums)
{
    int total = 0;
    int r = 0;

    if (matrix == 0 || insert_idx == 0 || window_sums == 0 || rows <= 0 || cols <= 0 || radius < 0)
        return 0;

    while (r < rows)
    {
        const int *row = matrix + r * cols;
        int low = 0;
        int high = cols - 1;

        while (low <= high)
        {
            int mid = low + (high - low) / 2;
            int value = row[mid];

            if (value < target)
                low = mid + 1;
            else
                high = mid - 1;
        }

        insert_idx[r] = low;

        int center = low;
        if (center >= cols)
            center = cols - 1;

        int left = center - radius;
        int right = center + radius;
        int c;
        int local = 0;

        if (left < 0)
            left = 0;
        if (right >= cols)
            right = cols - 1;

        c = left;
        while (c <= right)
        {
            local += row[c];
            c++;
        }

        window_sums[r] = local;
        total += local;
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rowwise_insertion_window_sum(const int *matrix, int rows, int cols, int target, int radius, int *insert_idx, int *window_sums)
{
    int total = 0;
    int r = 0;

    if (matrix == 0 || insert_idx == 0 || window_sums == 0 || rows <= 0 || cols <= 0 || radius < 0)
        return 0;

    while (r < rows)
    {
        const int *row = matrix + r * cols;
        int low = 0;
        int high = cols - 1;

        while (low <= high)
        {
            int mid = low + (high - low) / 2;
            int value = row[mid];

            if (value < target)
                low = mid + 1;
            else
                high = mid - 1;
        }

        insert_idx[r] = low;

        int center = low;
        if (center >= cols)
            center = cols - 1;

        int left = center - radius;
        int right = center + radius;
        int local = 0;

        if (left < 0)
            left = 0;
        if (right >= cols)
            right = cols - 1;

        {
            const int *p = row + left;
            int remaining = right - left + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (remaining >= (int)vlmax)
            {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                p += (int)vlmax;
                remaining -= (int)vlmax;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int vec_sum = 0;
            __riscv_vse32_v_i32m1((int32_t *)&vec_sum, red, 1);
            local += vec_sum;

            while (remaining-- > 0) {
                local += *p++;
            }
        }

        window_sums[r] = local;
        total += local;
        r++;
    }

    return total;
}
