/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2394
 * Dataset record id: teacher::codenet_56d091b813442e5d_variant_b::grounded_direct_v1
 * sample_id: codenet_56d091b813442e5d_variant_b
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
int min_neighborhood_pattern_score(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols)
        return 0;

    int found = 0;
    int best = 0;

    for (int r = 1; r < rows - 1; ++r)
    {
        for (int c = 1; c < cols - 1; ++c)
        {
            int idx = r * stride + c;
            int pattern_sum[5];

            pattern_sum[0] = matrix[idx - stride - 1] + matrix[idx - stride] + matrix[idx - stride + 1];
            pattern_sum[1] = matrix[idx - 1] + matrix[idx] + matrix[idx + 1];
            pattern_sum[2] = matrix[idx + stride - 1] + matrix[idx + stride] + matrix[idx + stride + 1];
            pattern_sum[3] = matrix[idx - stride - 1] + matrix[idx] + matrix[idx + stride + 1];
            pattern_sum[4] = matrix[idx - stride + 1] + matrix[idx] + matrix[idx + stride - 1];

            int local_min = pattern_sum[0];
            for (int k = 1; k < 5; ++k)
            {
                if (pattern_sum[k] < local_min)
                    local_min = pattern_sum[k];
            }

            if (!found || local_min < best)
            {
                best = local_min;
                found = 1;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_neighborhood_pattern_score(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols)
        return 0;

    const int count = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)0x7fffffff, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_top = matrix + (r - 1) * stride + 1;
        const int *row_mid = matrix + r * stride + 1;
        const int *row_bot = matrix + (r + 1) * stride + 1;

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            const int *top = row_top + i;
            const int *mid = row_mid + i;
            const int *bot = row_bot + i;

            vint32m1_t vtop_l = __riscv_vle32_v_i32m1(top - 1, vl);
            vint32m1_t vtop_c = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t vtop_r = __riscv_vle32_v_i32m1(top + 1, vl);

            vint32m1_t vmid_l = __riscv_vle32_v_i32m1(mid - 1, vl);
            vint32m1_t vmid_c = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t vmid_r = __riscv_vle32_v_i32m1(mid + 1, vl);

            vint32m1_t vbot_l = __riscv_vle32_v_i32m1(bot - 1, vl);
            vint32m1_t vbot_c = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t vbot_r = __riscv_vle32_v_i32m1(bot + 1, vl);

            vint32m1_t p0 = __riscv_vadd_vv_i32m1(vtop_l, vtop_c, vl);
            p0 = __riscv_vadd_vv_i32m1(p0, vtop_r, vl);

            vint32m1_t p1 = __riscv_vadd_vv_i32m1(vmid_l, vmid_c, vl);
            p1 = __riscv_vadd_vv_i32m1(p1, vmid_r, vl);

            vint32m1_t p2 = __riscv_vadd_vv_i32m1(vbot_l, vbot_c, vl);
            p2 = __riscv_vadd_vv_i32m1(p2, vbot_r, vl);

            vint32m1_t p3 = __riscv_vadd_vv_i32m1(vtop_l, vmid_c, vl);
            p3 = __riscv_vadd_vv_i32m1(p3, vbot_r, vl);

            vint32m1_t p4 = __riscv_vadd_vv_i32m1(vtop_r, vmid_c, vl);
            p4 = __riscv_vadd_vv_i32m1(p4, vbot_l, vl);

            vint32m1_t vmin = __riscv_vmin_vv_i32m1(p0, p1, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, p2, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, p3, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, p4, vl);

            vbest = __riscv_vmin_vv_i32m1(vbest, vmin, vl);
            i += (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)0x7fffffff, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);

    int best = 0;
    __riscv_vse32_v_i32m1(&best, vred, 1);
    return best;
}
