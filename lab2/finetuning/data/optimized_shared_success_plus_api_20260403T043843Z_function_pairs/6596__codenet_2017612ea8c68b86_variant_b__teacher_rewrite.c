/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6596
 * Dataset record id: teacher::codenet_2017612ea8c68b86_variant_b::typed_lane_retry_v1
 * sample_id: codenet_2017612ea8c68b86_variant_b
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
int locate_best_block_match(const int *matrix, int rows, int cols,
                            const int *pattern, int p_rows, int p_cols)
{
    int r, c, pr, pc;
    int best_pos = -1;
    long long best_cost = 0;
    int has_best = 0;

    if (matrix == 0 || pattern == 0 || p_rows <= 0 || p_cols <= 0)
        return -1;
    if (rows < p_rows || cols < p_cols)
        return -1;

    for (r = 0; r <= rows - p_rows; r++)
    {
        for (c = 0; c <= cols - p_cols; c++)
        {
            long long cost = 0;
            for (pr = 0; pr < p_rows; pr++)
            {
                int mbase = (r + pr) * cols + c;
                int pbase = pr * p_cols;
                for (pc = 0; pc < p_cols; pc++)
                {
                    long long diff = (long long)matrix[mbase + pc] - (long long)pattern[pbase + pc];
                    cost += (diff >= 0) ? diff : -diff;
                }
            }
            if (!has_best || cost < best_cost)
            {
                best_cost = cost;
                best_pos = r * cols + c;
                has_best = 1;
            }
        }
    }

    return best_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_best_block_match(const int *matrix, int rows, int cols, const int *pattern, int p_rows,
                            int p_cols)
{
    int best_pos = -1;
    long long best_cost = 0;
    int has_best = 0;

    if (matrix == 0 || pattern == 0 || p_rows <= 0 || p_cols <= 0)
        return -1;
    if (rows < p_rows || cols < p_cols)
        return -1;

    int max_r = rows - p_rows;
    int max_c = cols - p_cols;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)p_cols);
    int vlmax_i = (int)vlmax;

    for (int r = 0; r <= max_r; r++)
    {
        for (int c = 0; c <= max_c; c++)
        {
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            long long tail_sum = 0;

            for (int pr = 0; pr < p_rows; pr++)
            {
                const int *mrow_base = matrix + (r + pr) * cols + c;
                const int *prow_base = pattern + pr * p_cols;
                const int32_t *mrow = (const int32_t *)mrow_base;
                const int32_t *prow = (const int32_t *)prow_base;

                int pc = 0;
                for (; pc + vlmax_i <= p_cols; pc += vlmax_i)
                {
                    vint32m1_t vm = __riscv_vle32_v_i32m1(mrow + pc, vlmax);
                    vint32m1_t vp = __riscv_vle32_v_i32m1(prow + pc, vlmax);

                    vint64m2_t vdiff = __riscv_vwsub_vv_i64m2(vm, vp, vlmax);
                    vbool32_t neg_mask = __riscv_vmslt_vx_i64m2_b32(vdiff, 0, vlmax);
                    vint64m2_t vneg = __riscv_vneg_v_i64m2(vdiff, vlmax);
                    vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(vdiff, vneg, neg_mask, vlmax);

                    vacc = __riscv_vadd_vv_i64m2(vacc, vabs, vlmax);
                }

                for (; pc < p_cols; pc++)
                {
                    long long diff = (long long)mrow_base[pc] - (long long)prow_base[pc];
                    tail_sum += (diff >= 0) ? diff : -diff;
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            int64_t sum_arr[1];
            __riscv_vse64_v_i64m1(sum_arr, vsum, 1);
            long long cost = (long long)sum_arr[0] + tail_sum;

            if (!has_best || cost < best_cost)
            {
                best_cost = cost;
                best_pos = r * cols + c;
                has_best = 1;
            }
        }
    }

    return best_pos;
}
