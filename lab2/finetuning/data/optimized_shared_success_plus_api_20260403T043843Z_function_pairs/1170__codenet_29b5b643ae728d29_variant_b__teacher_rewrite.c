/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1170
 * Dataset record id: teacher::codenet_29b5b643ae728d29_variant_b::grounded_direct_v1
 * sample_id: codenet_29b5b643ae728d29_variant_b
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
int score_block_neighborhoods(const int *matrix, int rows, int cols, int stride,
                              int block_h, int block_w, int threshold,
                              int *scores, int score_stride) {
    if (!matrix || !scores || rows <= 0 || cols <= 0 || stride < cols || score_stride < cols ||
        block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = scores + r * score_stride;
        for (int c = 0; c < cols; ++c) {
            out_row[c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_prev = matrix + (r - 1) * stride;
                const int *row_cur = matrix + r * stride;
                const int *row_next = matrix + (r + 1) * stride;
                int *out_row = scores + r * score_stride;

                for (int c = bc; c < c_end; ++c) {
                    int center = row_cur[c];
                    int neighbor_sum =
                        row_prev[c - 1] + row_prev[c] + row_prev[c + 1] +
                        row_cur[c - 1]                 + row_cur[c + 1] +
                        row_next[c - 1] + row_next[c] + row_next[c + 1];

                    int diff = neighbor_sum - center;
                    if (diff > 0) {
                        out_row[c] = diff;
                        if (diff >= threshold) {
                            count += 1;
                        }
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_block_neighborhoods(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int threshold, int *scores, int score_stride)
{
    if (!matrix || !scores || rows <= 0 || cols <= 0 || stride < cols || score_stride < cols ||
        block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = scores + r * score_stride;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_row + c, vzero, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int count_threshold = (threshold > 1) ? threshold : 1;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_prev = matrix + (r - 1) * stride;
                const int *row_cur = matrix + r * stride;
                const int *row_next = matrix + (r + 1) * stride;
                int *out_row = scores + r * score_stride;

                for (int c = bc; c < c_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    vint32m1_t v_prev_l = __riscv_vle32_v_i32m1(row_prev + c - 1, vl);
                    vint32m1_t v_prev_m = __riscv_vle32_v_i32m1(row_prev + c, vl);
                    vint32m1_t v_prev_r = __riscv_vle32_v_i32m1(row_prev + c + 1, vl);
                    vint32m1_t v_cur_l  = __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
                    vint32m1_t v_cur_r  = __riscv_vle32_v_i32m1(row_cur + c + 1, vl);
                    vint32m1_t v_next_l = __riscv_vle32_v_i32m1(row_next + c - 1, vl);
                    vint32m1_t v_next_m = __riscv_vle32_v_i32m1(row_next + c, vl);
                    vint32m1_t v_next_r = __riscv_vle32_v_i32m1(row_next + c + 1, vl);
                    vint32m1_t v_center = __riscv_vle32_v_i32m1(row_cur + c, vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_prev_l, v_prev_m, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_prev_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_cur_l, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_cur_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_next_l, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_next_m, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_next_r, vl);

                    vint32m1_t v_diff = __riscv_vsub_vv_i32m1(v_sum, v_center, vl);
                    vint32m1_t v_out = __riscv_vmax_vx_i32m1(v_diff, 0, vl);
                    __riscv_vse32_v_i32m1(out_row + c, v_out, vl);

                    vbool32_t m_cnt = __riscv_vmsge_vx_i32m1_b32(v_diff, count_threshold, vl);
                    vcount = __riscv_vadd_vx_i32m1_m(m_cnt, vcount, 1, vl);

                    c += (int)vl;
                }
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
