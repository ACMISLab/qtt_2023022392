/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4844
 * Dataset record id: teacher::codenet_bd9a1c498c42ef30_variant_b::grounded_direct_v1
 * sample_id: codenet_bd9a1c498c42ef30_variant_b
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
long long count_neighbor_path_sum_matches(const int *matrix, int rows, int cols, int path_len, long long target_sum) {
    enum { MAX_PATH_LEN = 128 };
    if (matrix == 0 || rows <= 0 || cols <= 0 || path_len <= 0 || path_len > rows || path_len > MAX_PATH_LEN) {
        return 0;
    }

    long long total_matches = 0;
    int start_col = 0;

    while (start_col < cols) {
        int col_stack[MAX_PATH_LEN];
        int next_delta_stack[MAX_PATH_LEN];
        long long sum_stack[MAX_PATH_LEN];
        int depth = 0;

        col_stack[0] = start_col;
        sum_stack[0] = matrix[start_col];
        next_delta_stack[0] = -1;

        while (1) {
            if (depth == path_len - 1) {
                if (sum_stack[depth] == target_sum) {
                    total_matches++;
                }
                if (depth == 0) {
                    break;
                }
                depth--;
                continue;
            }

            if (next_delta_stack[depth] > 1) {
                next_delta_stack[depth] = -1;
                if (depth == 0) {
                    break;
                }
                depth--;
                continue;
            }

            {
                int delta = next_delta_stack[depth];
                int next_col;
                int next_depth;
                next_delta_stack[depth]++;

                next_col = col_stack[depth] + delta;
                if (next_col < 0 || next_col >= cols) {
                    continue;
                }

                next_depth = depth + 1;
                col_stack[next_depth] = next_col;
                sum_stack[next_depth] = sum_stack[depth] + matrix[next_depth * cols + next_col];
                next_delta_stack[next_depth] = -1;
                depth = next_depth;
            }
        }

        start_col++;
    }

    return total_matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_neighbor_path_sum_matches(const int *matrix, int rows, int cols, int path_len, long long target_sum)
{
    enum { MAX_PATH_LEN = 128 };
    if (matrix == 0 || rows <= 0 || cols <= 0 || path_len <= 0 || path_len > rows || path_len > MAX_PATH_LEN) {
        return 0;
    }

    if (path_len == 1) {
        if (target_sum < (-2147483647LL - 1LL) || target_sum > 2147483647LL) {
            return 0;
        }
        int target = (int)target_sum;

        const size_t n_u = (size_t)cols;
        const size_t vlmax = __riscv_vsetvl_e32m1(n_u);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
        vint32m1_t vacc = vzero;

        for (size_t i = 0; i < n_u; i += vlmax) {
            size_t rem = n_u - i;
            vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            vint32m1_t v = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(matrix + i), vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, m_act, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, target, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m_act, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(meq, vacc, vone, vlmax);
        }

        return (long long)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
    }

    long long total_matches = 0;
    int start_col = 0;

    while (start_col < cols) {
        int col_stack[MAX_PATH_LEN];
        int next_delta_stack[MAX_PATH_LEN];
        long long sum_stack[MAX_PATH_LEN];
        int depth = 0;

        col_stack[0] = start_col;
        sum_stack[0] = (long long)matrix[start_col];
        next_delta_stack[0] = -1;

        while (1) {
            if (depth == path_len - 1) {
                if (sum_stack[depth] == target_sum) {
                    total_matches++;
                }
                if (depth == 0) {
                    break;
                }
                depth--;
                continue;
            }

            if (next_delta_stack[depth] > 1) {
                next_delta_stack[depth] = -1;
                if (depth == 0) {
                    break;
                }
                depth--;
                continue;
            }

            {
                int delta = next_delta_stack[depth];
                int cur_col = col_stack[depth];
                int next_col;
                int next_depth;
                long long next_sum;

                next_delta_stack[depth]++;

                next_col = cur_col + delta;
                if (next_col < 0 || next_col >= cols) {
                    continue;
                }

                next_depth = depth + 1;

                if (cur_col > 0 && cur_col + 1 < cols) {
                    int row_base = next_depth * cols + (cur_col - 1);
                    int64_t vals64[3];
                    size_t vl = __riscv_vsetvl_e64m1(3);
                    vint64m1_t vvals;
                    vint64m1_t vbase;
                    vint64m1_t vsums;

                    vals64[0] = (int64_t)matrix[row_base];
                    vals64[1] = (int64_t)matrix[row_base + 1];
                    vals64[2] = (int64_t)matrix[row_base + 2];

                    vvals = __riscv_vle64_v_i64m1(vals64, vl);
                    vbase = __riscv_vmv_v_x_i64m1((int64_t)sum_stack[depth], vl);
                    vsums = __riscv_vadd_vv_i64m1(vbase, vvals, vl);
                    vint64m1_t vsel = __riscv_vslidedown_vx_i64m1(vsums, (size_t)(delta + 1), vl);
                    next_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsel);
                } else {
                    next_sum = sum_stack[depth] + (long long)matrix[next_depth * cols + next_col];
                }

                col_stack[next_depth] = next_col;
                sum_stack[next_depth] = next_sum;
                next_delta_stack[next_depth] = -1;
                depth = next_depth;
            }
        }

        start_col++;
    }

    return total_matches;
}
