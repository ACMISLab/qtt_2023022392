/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4397
 * Dataset record id: teacher::codenet_a9a86cba9dbde4f9_variant_b::grounded_direct_v1
 * sample_id: codenet_a9a86cba9dbde4f9_variant_b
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
int rank_matrix_blocks(const int *matrix, int rows, int cols, int stride,
                       int block_h, int block_w, int out[][3], int out_cap) {
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0 || out_cap <= 0) {
        return 0;
    }

    int count = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long center_sum = 0;
            long long neighbor_sum = 0;
            int cells = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * stride + c;
                    int v = matrix[idx];
                    center_sum += v;
                    ++cells;

                    if (r > 0) neighbor_sum += matrix[(r - 1) * stride + c];
                    if (r + 1 < rows) neighbor_sum += matrix[(r + 1) * stride + c];
                    if (c > 0) neighbor_sum += matrix[r * stride + (c - 1)];
                    if (c + 1 < cols) neighbor_sum += matrix[r * stride + (c + 1)];
                }
            }

            int score = 0;
            if (cells > 0) {
                int mean_center = (int)(center_sum / cells);
                int mean_neighbor = (int)(neighbor_sum / (cells * 4));
                score = mean_center * 3 - mean_neighbor;
            }

            if (count < out_cap) {
                out[count][0] = br;
                out[count][1] = bc;
                out[count][2] = score;
                ++count;
            }
        }
    }

    for (int i = 0; i < count - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < count; ++j) {
            if (out[j][2] > out[best][2] ||
                (out[j][2] == out[best][2] && out[j][0] < out[best][0]) ||
                (out[j][2] == out[best][2] && out[j][0] == out[best][0] && out[j][1] < out[best][1])) {
                best = j;
            }
        }

        if (best != i) {
            int t0 = out[i][0];
            int t1 = out[i][1];
            int t2 = out[i][2];
            out[i][0] = out[best][0];
            out[i][1] = out[best][1];
            out[i][2] = out[best][2];
            out[best][0] = t0;
            out[best][1] = t1;
            out[best][2] = t2;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rank_matrix_blocks(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int out[][3], int out_cap)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0 || out_cap <= 0) {
        return 0;
    }

    int count = 0;
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            long long center_sum = 0;
            long long neighbor_sum = 0;
            int cells = 0;

            int vec_begin = bc < 1 ? 1 : bc;
            int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

            size_t vlmax = 0;
            vint64m2_t vzero_acc;
            vint64m1_t vzero64;
            vint64m2_t vcenter_acc;
            vint64m2_t vnei_acc;
            if (vec_begin < vec_end) {
                vlmax = __riscv_vsetvl_e32m1((size_t)(vec_end - vec_begin));
                vzero_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
                vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                vcenter_acc = vzero_acc;
                vnei_acc = vzero_acc;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride;

                for (int c = bc; c < vec_begin; ++c) {
                    int idx = r * stride + c;
                    int v = matrix[idx];
                    center_sum += v;
                    ++cells;
                    if (r > 0) neighbor_sum += matrix[(r - 1) * stride + c];
                    if (r + 1 < rows) neighbor_sum += matrix[(r + 1) * stride + c];
                    if (c > 0) neighbor_sum += matrix[r * stride + (c - 1)];
                    if (c + 1 < cols) neighbor_sum += matrix[r * stride + (c + 1)];
                }

                for (int c = vec_begin; c < vec_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    vint32m1_t v_center = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                    vint32m1_t v_nei = __riscv_vmv_v_x_i32m1(0, vl);
                    if (r > 0) {
                        vint32m1_t v_top = __riscv_vle32_v_i32m1(matrix + (r - 1) * stride + c, vl);
                        v_nei = __riscv_vadd_vv_i32m1(v_nei, v_top, vl);
                    }
                    if (r + 1 < rows) {
                        vint32m1_t v_bot = __riscv_vle32_v_i32m1(matrix + (r + 1) * stride + c, vl);
                        v_nei = __riscv_vadd_vv_i32m1(v_nei, v_bot, vl);
                    }
                    vint32m1_t v_left = __riscv_vle32_v_i32m1(row_ptr + (c - 1), vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(row_ptr + (c + 1), vl);
                    v_nei = __riscv_vadd_vv_i32m1(v_nei, v_left, vl);
                    v_nei = __riscv_vadd_vv_i32m1(v_nei, v_right, vl);

                    vint64m2_t v_center64 = __riscv_vwadd_vx_i64m2(v_center, 0, vl);
                    vint64m2_t v_nei64 = __riscv_vwadd_vx_i64m2(v_nei, 0, vl);
                    vcenter_acc = __riscv_vadd_vv_i64m2(vcenter_acc, v_center64, vl);
                    vnei_acc = __riscv_vadd_vv_i64m2(vnei_acc, v_nei64, vl);
                    cells += (int)vl;
                    c += (int)vl;
                }

                for (int c = vec_end; c < c_end; ++c) {
                    int idx = r * stride + c;
                    int v = matrix[idx];
                    center_sum += v;
                    ++cells;
                    if (r > 0) neighbor_sum += matrix[(r - 1) * stride + c];
                    if (r + 1 < rows) neighbor_sum += matrix[(r + 1) * stride + c];
                    if (c > 0) neighbor_sum += matrix[r * stride + (c - 1)];
                    if (c + 1 < cols) neighbor_sum += matrix[r * stride + (c + 1)];
                }
            }

            if (vec_begin < vec_end) {
                vint64m1_t vcenter_sum = __riscv_vredsum_vs_i64m2_i64m1(vcenter_acc, vzero64, vlmax);
                vint64m1_t vnei_sum = __riscv_vredsum_vs_i64m2_i64m1(vnei_acc, vzero64, vlmax);

                int64_t center64 = 0;
                int64_t nei64 = 0;
                __riscv_vse64_v_i64m1(&center64, vcenter_sum, 1);
                __riscv_vse64_v_i64m1(&nei64, vnei_sum, 1);
                center_sum += (long long)center64;
                neighbor_sum += (long long)nei64;
            }

            int score = 0;
            if (cells > 0) {
                int mean_center = (int)(center_sum / cells);
                int mean_neighbor = (int)(neighbor_sum / (cells * 4));
                score = mean_center * 3 - mean_neighbor;
            }

            if (count < out_cap) {
                out[count][0] = br;
                out[count][1] = bc;
                out[count][2] = score;
                ++count;
            }
        }
    }

    for (int i = 0; i < count - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < count; ++j) {
            if (out[j][2] > out[best][2] ||
                (out[j][2] == out[best][2] && out[j][0] < out[best][0]) ||
                (out[j][2] == out[best][2] && out[j][0] == out[best][0] && out[j][1] < out[best][1])) {
                best = j;
            }
        }

        if (best != i) {
            int t0 = out[i][0];
            int t1 = out[i][1];
            int t2 = out[i][2];
            out[i][0] = out[best][0];
            out[i][1] = out[best][1];
            out[i][2] = out[best][2];
            out[best][0] = t0;
            out[best][1] = t1;
            out[best][2] = t2;
        }
    }

    return count;
}
