/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2559
 * Dataset record id: teacher::codenet_5c681e7c556d5be2_variant_b::grounded_direct_v1
 * sample_id: codenet_5c681e7c556d5be2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void reorder_rows_by_neighborhood_score(const float *src, float *dst, int rows, int cols, float *row_score, int *order)
{
    if (src == 0 || dst == 0 || row_score == 0 || order == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int row_base = r * cols;
        int up_base = (r > 0 ? r - 1 : r) * cols;
        int down_base = (r + 1 < rows ? r + 1 : r) * cols;
        float acc = 0.0f;
        int c = 0;

        while (c < cols) {
            int left = (c > 0) ? c - 1 : c;
            int right = (c + 1 < cols) ? c + 1 : c;

            float center = src[row_base + c];
            float cross = src[row_base + left] + src[row_base + right]
                        + src[up_base + c] + src[down_base + c];
            acc += cross - 4.0f * center;
            c++;
        }

        row_score[r] = acc;
        order[r] = r;
        r++;
    }

    int sorted = 0;
    while (sorted + 1 < rows) {
        int min_pos = sorted;
        int current = sorted + 1;

        while (current < rows) {
            if (row_score[current] < row_score[min_pos]) {
                min_pos = current;
            }
            current++;
        }

        if (min_pos != sorted) {
            float tmp_score = row_score[sorted];
            row_score[sorted] = row_score[min_pos];
            row_score[min_pos] = tmp_score;

            int tmp_idx = order[sorted];
            order[sorted] = order[min_pos];
            order[min_pos] = tmp_idx;
        }

        sorted++;
    }

    r = 0;
    while (r < rows) {
        int src_row_base = order[r] * cols;
        int dst_row_base = r * cols;
        int c = 0;

        while (c < cols) {
            dst[dst_row_base + c] = src[src_row_base + c];
            c++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_rows_by_neighborhood_score(const float *src, float *dst, int rows, int cols, float *row_score, int *order)
{
    if (src == 0 || dst == 0 || row_score == 0 || order == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int row_base = r * cols;
        int up_base = (r > 0 ? r - 1 : r) * cols;
        int down_base = (r + 1 < rows ? r + 1 : r) * cols;
        const float *row_ptr = src + row_base;
        const float *up_ptr = src + up_base;
        const float *down_ptr = src + down_base;
        float acc = 0.0f;

        {
            int c0_right = (cols > 1) ? 1 : 0;
            float center = row_ptr[0];
            float cross = row_ptr[0] + row_ptr[c0_right] + up_ptr[0] + down_ptr[0];
            acc += cross - 4.0f * center;
        }

        if (cols > 2) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vfloat32m1_t v_center = __riscv_vle32_v_f32m1(row_ptr + c, vl);
                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_ptr + c - 1, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_ptr + c + 1, vl);
                vfloat32m1_t v_up = __riscv_vle32_v_f32m1(up_ptr + c, vl);
                vfloat32m1_t v_down = __riscv_vle32_v_f32m1(down_ptr + c, vl);

                vfloat32m1_t v_cross = __riscv_vfadd_vv_f32m1(v_left, v_right, vl);
                v_cross = __riscv_vfadd_vv_f32m1(v_cross, v_up, vl);
                v_cross = __riscv_vfadd_vv_f32m1(v_cross, v_down, vl);
                vfloat32m1_t v_term = __riscv_vfadd_vv_f32m1(v_cross, __riscv_vfmul_vf_f32m1(v_center, -4.0f, vl), vl);

                vacc = __riscv_vfadd_vv_f32m1(vacc, v_term, vl);

                c += (int)vl;
            }

            size_t vlred = __riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlred);
            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlred);
            size_t one = __riscv_vsetvl_e32m1(1);
            float sum_buf[1];
            __riscv_vse32_v_f32m1(sum_buf, vred, one);
            acc += sum_buf[0];
        }

        if (cols > 1) {
            int cl = cols - 1;
            int cl_left = cl - 1;
            float center = row_ptr[cl];
            float cross = row_ptr[cl_left] + row_ptr[cl] + up_ptr[cl] + down_ptr[cl];
            acc += cross - 4.0f * center;
        }

        row_score[r] = acc;
        order[r] = r;
        r++;
    }

    int sorted = 0;
    while (sorted + 1 < rows) {
        int min_pos = sorted;
        int current = sorted + 1;

        while (current < rows) {
            if (row_score[current] < row_score[min_pos]) {
                min_pos = current;
            }
            current++;
        }

        if (min_pos != sorted) {
            float tmp_score = row_score[sorted];
            row_score[sorted] = row_score[min_pos];
            row_score[min_pos] = tmp_score;

            int tmp_idx = order[sorted];
            order[sorted] = order[min_pos];
            order[min_pos] = tmp_idx;
        }

        sorted++;
    }

    r = 0;
    while (r < rows) {
        int src_row_base = order[r] * cols;
        int dst_row_base = r * cols;
        int c = 0;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + src_row_base + c, vl);
            __riscv_vse32_v_f32m1(dst + dst_row_base + c, v, vl);
            c += (int)vl;
        }

        r++;
    }
}
