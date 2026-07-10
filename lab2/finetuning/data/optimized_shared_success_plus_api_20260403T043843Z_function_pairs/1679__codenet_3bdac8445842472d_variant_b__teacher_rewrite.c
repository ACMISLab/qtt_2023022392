/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1679
 * Dataset record id: teacher::codenet_3bdac8445842472d_variant_b::grounded_direct_v1
 * sample_id: codenet_3bdac8445842472d_variant_b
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
int accumulate_3x3_matches(int rows, int cols, const int matrix[rows][cols], int target, int out[rows][cols])
{
    int i, j, di, dj;
    int matches = 0;

    for (i = 0; i < rows; ++i)
    {
        for (j = 0; j < cols; ++j)
        {
            int sum = 0;
            for (di = -1; di <= 1; ++di)
            {
                int ni = i + di;
                if (ni < 0 || ni >= rows)
                    continue;

                for (dj = -1; dj <= 1; ++dj)
                {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols)
                        continue;
                    sum += matrix[ni][nj];
                }
            }

            if (sum == target)
            {
                out[i][j] = 1;
                ++matches;
            }
            else
            {
                out[i][j] = 0;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_3x3_matches(int rows, int cols, const int matrix[rows][cols], int target, int out[rows][cols])
{
    int matches = 0;

    for (int i = 0; i < rows; ++i)
    {
        if (i <= 0 || i >= rows - 1 || cols < 3)
        {
            for (int j = 0; j < cols; ++j)
            {
                int sum = 0;
                for (int di = -1; di <= 1; ++di)
                {
                    int ni = i + di;
                    if ((unsigned)ni >= (unsigned)rows)
                        continue;

                    for (int dj = -1; dj <= 1; ++dj)
                    {
                        int nj = j + dj;
                        if ((unsigned)nj >= (unsigned)cols)
                            continue;
                        sum += matrix[ni][nj];
                    }
                }

                int is_match = (sum == target);
                out[i][j] = is_match;
                matches += is_match;
            }
            continue;
        }

        {
            int sum_left = matrix[i - 1][0] + matrix[i - 1][1]
                         + matrix[i][0] + matrix[i][1]
                         + matrix[i + 1][0] + matrix[i + 1][1];
            int is_match = (sum_left == target);
            out[i][0] = is_match;
            matches += is_match;
        }

        const int interior = cols - 2;
        size_t vl = __riscv_vsetvl_e32m1((size_t)interior);
        if (vl >= 2)
        {
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            const int vl_i = (int)vl;
            const int full_len = (interior / vl_i) * vl_i;
            const int j_limit = 1 + full_len;

            for (int j = 1; j < j_limit; j += vl_i)
            {
                const int32_t *r0 = (const int32_t *)&matrix[i - 1][j - 1];
                const int32_t *r1 = (const int32_t *)&matrix[i][j - 1];
                const int32_t *r2 = (const int32_t *)&matrix[i + 1][j - 1];

                vint32m1_t v00 = __riscv_vle32_v_i32m1(r0, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(r0 + 1, vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(r0 + 2, vl);

                vint32m1_t v10 = __riscv_vle32_v_i32m1(r1, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(r1 + 1, vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(r1 + 2, vl);

                vint32m1_t v20 = __riscv_vle32_v_i32m1(r2, vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(r2 + 1, vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(r2 + 2, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);

                vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, eq, vl);
                __riscv_vse32_v_i32m1((int32_t *)&out[i][j], vout, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vout, vl);
            }

            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
            int32_t row_matches = 0;
            __riscv_vse32_v_i32m1(&row_matches, vsum, 1);
            matches += (int)row_matches;

            for (int j = j_limit; j <= cols - 2; ++j)
            {
                int sum = 0;
                sum += matrix[i - 1][j - 1] + matrix[i - 1][j] + matrix[i - 1][j + 1];
                sum += matrix[i][j - 1] + matrix[i][j] + matrix[i][j + 1];
                sum += matrix[i + 1][j - 1] + matrix[i + 1][j] + matrix[i + 1][j + 1];
                int is_match = (sum == target);
                out[i][j] = is_match;
                matches += is_match;
            }
        }
        else
        {
            for (int j = 1; j <= cols - 2; ++j)
            {
                int sum = 0;
                sum += matrix[i - 1][j - 1] + matrix[i - 1][j] + matrix[i - 1][j + 1];
                sum += matrix[i][j - 1] + matrix[i][j] + matrix[i][j + 1];
                sum += matrix[i + 1][j - 1] + matrix[i + 1][j] + matrix[i + 1][j + 1];
                int is_match = (sum == target);
                out[i][j] = is_match;
                matches += is_match;
            }
        }

        {
            int sum_right = matrix[i - 1][cols - 2] + matrix[i - 1][cols - 1]
                          + matrix[i][cols - 2] + matrix[i][cols - 1]
                          + matrix[i + 1][cols - 2] + matrix[i + 1][cols - 1];
            int is_match = (sum_right == target);
            out[i][cols - 1] = is_match;
            matches += is_match;
        }
    }

    return matches;
}
