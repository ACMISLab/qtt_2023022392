/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1251
 * Dataset record id: teacher::codenet_2c8900a885dffd0e_variant_b::grounded_direct_v1
 * sample_id: codenet_2c8900a885dffd0e_variant_b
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
int accumulate_rowwise_laplacian(int rows, int cols, const int grid[rows][cols], long long *score)
{
    if (!grid || !score || rows < 3 || cols < 3)
        return 0;

    long long total = 0;
    int r = 1;

    while (r < rows - 1)
    {
        int left = 1;
        int right = cols - 2;

        while (left <= right)
        {
            if (grid[r][left] < 0)
            {
                left++;
                continue;
            }
            if (grid[r][right] < 0)
            {
                right--;
                continue;
            }

            int nsum_left =
                grid[r - 1][left - 1] + grid[r - 1][left] + grid[r - 1][left + 1] +
                grid[r][left - 1] + grid[r][left + 1] +
                grid[r + 1][left - 1] + grid[r + 1][left] + grid[r + 1][left + 1];

            total += (long long)grid[r][left] * 8 - nsum_left;

            if (left != right)
            {
                int nsum_right =
                    grid[r - 1][right - 1] + grid[r - 1][right] + grid[r - 1][right + 1] +
                    grid[r][right - 1] + grid[r][right + 1] +
                    grid[r + 1][right - 1] + grid[r + 1][right] + grid[r + 1][right + 1];

                total += (long long)grid[r][right] * 8 - nsum_right;
            }

            left++;
            right--;
        }

        r++;
    }

    *score = total;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_rowwise_laplacian(int rows, int cols, const int grid[rows][cols], long long *score)
{
    if (!grid || !score || rows < 3 || cols < 3)
        return 0;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int r = 1; r < rows - 1; ++r)
    {
        int c = 1;
        const int end = cols - 1;

        while (c < end)
        {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            const int32_t *up = (const int32_t *)&grid[r - 1][c];
            const int32_t *mid = (const int32_t *)&grid[r][c];
            const int32_t *dn = (const int32_t *)&grid[r + 1][c];

            vint32m1_t v_up_l = __riscv_vle32_v_i32m1(up - 1, vl);
            vint32m1_t v_up_c = __riscv_vle32_v_i32m1(up, vl);
            vint32m1_t v_up_r = __riscv_vle32_v_i32m1(up + 1, vl);

            vint32m1_t v_mid_l = __riscv_vle32_v_i32m1(mid - 1, vl);
            vint32m1_t v_mid_c = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t v_mid_r = __riscv_vle32_v_i32m1(mid + 1, vl);

            vint32m1_t v_dn_l = __riscv_vle32_v_i32m1(dn - 1, vl);
            vint32m1_t v_dn_c = __riscv_vle32_v_i32m1(dn, vl);
            vint32m1_t v_dn_r = __riscv_vle32_v_i32m1(dn + 1, vl);

            vint32m1_t v_nsum = __riscv_vadd_vv_i32m1(v_up_l, v_up_c, vl);
            v_nsum = __riscv_vadd_vv_i32m1(v_nsum, v_up_r, vl);
            v_nsum = __riscv_vadd_vv_i32m1(v_nsum, v_mid_l, vl);
            v_nsum = __riscv_vadd_vv_i32m1(v_nsum, v_mid_r, vl);
            v_nsum = __riscv_vadd_vv_i32m1(v_nsum, v_dn_l, vl);
            v_nsum = __riscv_vadd_vv_i32m1(v_nsum, v_dn_c, vl);
            v_nsum = __riscv_vadd_vv_i32m1(v_nsum, v_dn_r, vl);

            vint32m1_t v_center8 = __riscv_vmul_vx_i32m1(v_mid_c, 8, vl);
            vint32m1_t v_lap = __riscv_vsub_vv_i32m1(v_center8, v_nsum, vl);

            vbool32_t keep = __riscv_vmsge_vx_i32m1_b32(v_mid_c, 0, vl);
            vacc = __riscv_vwmacc_vx_i64m2_m(keep, vacc, 1, v_lap, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    *score = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    return 1;
}
