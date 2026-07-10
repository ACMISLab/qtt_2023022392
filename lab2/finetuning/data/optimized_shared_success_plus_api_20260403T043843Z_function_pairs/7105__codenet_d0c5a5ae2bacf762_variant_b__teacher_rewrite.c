/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7105
 * Dataset record id: teacher::codenet_d0c5a5ae2bacf762_variant_b::grounded_direct_v1
 * sample_id: codenet_d0c5a5ae2bacf762_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void rebuild_segment_matrix(float *tree, int leaf_count, int rows, int cols) {
    int plane = rows * cols;
    for (int node = leaf_count - 1; node > 0; --node) {
        float *parent = tree + (long long)node * plane;
        const float *left = tree + (long long)(node * 2) * plane;
        const float *right = tree + (long long)(node * 2 + 1) * plane;

        for (int r = 0; r < rows; ++r) {
            int row_off = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_off + c;
                float center_sum = left[idx] + right[idx];
                float neighbor_sum = 0.0f;

                if (r > 0) {
                    int up = idx - cols;
                    neighbor_sum += left[up] + right[up];
                }
                if (r + 1 < rows) {
                    int down = idx + cols;
                    neighbor_sum += left[down] + right[down];
                }
                if (c > 0) {
                    int l = idx - 1;
                    neighbor_sum += left[l] + right[l];
                }
                if (c + 1 < cols) {
                    int rr = idx + 1;
                    neighbor_sum += left[rr] + right[rr];
                }

                parent[idx] = 0.75f * center_sum + 0.0625f * neighbor_sum;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rebuild_segment_matrix(float *tree, int leaf_count, int rows, int cols)
{
    int plane = rows * cols;
    for (int node = leaf_count - 1; node > 0; --node) {
        float *parent = tree + (long long)node * plane;
        const float *left = tree + (long long)(node * 2) * plane;
        const float *right = tree + (long long)(node * 2 + 1) * plane;

        for (int r = 0; r < rows; ++r) {
            int row_off = r * cols;
            float *parent_row = parent + row_off;
            const float *left_row = left + row_off;
            const float *right_row = right + row_off;

            int has_up = (r > 0);
            int has_down = (r + 1 < rows);
            const float *left_up = has_up ? (left_row - cols) : left_row;
            const float *right_up = has_up ? (right_row - cols) : right_row;
            const float *left_down = has_down ? (left_row + cols) : left_row;
            const float *right_down = has_down ? (right_row + cols) : right_row;

            if (cols <= 2) {
                for (int c = 0; c < cols; ++c) {
                    float center_sum = left_row[c] + right_row[c];
                    float neighbor_sum = 0.0f;

                    if (has_up) {
                        neighbor_sum += left_up[c] + right_up[c];
                    }
                    if (has_down) {
                        neighbor_sum += left_down[c] + right_down[c];
                    }
                    if (c > 0) {
                        neighbor_sum += left_row[c - 1] + right_row[c - 1];
                    }
                    if (c + 1 < cols) {
                        neighbor_sum += left_row[c + 1] + right_row[c + 1];
                    }

                    parent_row[c] = 0.75f * center_sum + 0.0625f * neighbor_sum;
                }
                continue;
            }

            {
                float center_sum = left_row[0] + right_row[0];
                float neighbor_sum = left_row[1] + right_row[1];
                if (has_up) {
                    neighbor_sum += left_up[0] + right_up[0];
                }
                if (has_down) {
                    neighbor_sum += left_down[0] + right_down[0];
                }
                parent_row[0] = 0.75f * center_sum + 0.0625f * neighbor_sum;
            }

            int c = 1;
            int interior_end = cols - 2;
            if (has_up && has_down) {
                while (c <= interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));

                    vfloat32m1_t l_center = __riscv_vle32_v_f32m1(left_row + c, vl);
                    vfloat32m1_t r_center = __riscv_vle32_v_f32m1(right_row + c, vl);
                    vfloat32m1_t center_sum = __riscv_vfadd_vv_f32m1(l_center, r_center, vl);

                    vfloat32m1_t l_left = __riscv_vle32_v_f32m1(left_row + c - 1, vl);
                    vfloat32m1_t r_left = __riscv_vle32_v_f32m1(right_row + c - 1, vl);
                    vfloat32m1_t left_sum = __riscv_vfadd_vv_f32m1(l_left, r_left, vl);

                    vfloat32m1_t l_right = __riscv_vle32_v_f32m1(left_row + c + 1, vl);
                    vfloat32m1_t r_right = __riscv_vle32_v_f32m1(right_row + c + 1, vl);
                    vfloat32m1_t right_sum = __riscv_vfadd_vv_f32m1(l_right, r_right, vl);

                    vfloat32m1_t l_up = __riscv_vle32_v_f32m1(left_up + c, vl);
                    vfloat32m1_t r_up = __riscv_vle32_v_f32m1(right_up + c, vl);
                    vfloat32m1_t up_sum = __riscv_vfadd_vv_f32m1(l_up, r_up, vl);

                    vfloat32m1_t l_down = __riscv_vle32_v_f32m1(left_down + c, vl);
                    vfloat32m1_t r_down = __riscv_vle32_v_f32m1(right_down + c, vl);
                    vfloat32m1_t down_sum = __riscv_vfadd_vv_f32m1(l_down, r_down, vl);

                    vfloat32m1_t neighbor_sum = __riscv_vfadd_vv_f32m1(left_sum, right_sum, vl);
                    neighbor_sum = __riscv_vfadd_vv_f32m1(neighbor_sum, up_sum, vl);
                    neighbor_sum = __riscv_vfadd_vv_f32m1(neighbor_sum, down_sum, vl);

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(center_sum, 0.75f, vl);
                    out = __riscv_vfmacc_vf_f32m1(out, 0.0625f, neighbor_sum, vl);
                    __riscv_vse32_v_f32m1(parent_row + c, out, vl);

                    c += (int)vl;
                }
            } else if (has_up) {
                while (c <= interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));

                    vfloat32m1_t l_center = __riscv_vle32_v_f32m1(left_row + c, vl);
                    vfloat32m1_t r_center = __riscv_vle32_v_f32m1(right_row + c, vl);
                    vfloat32m1_t center_sum = __riscv_vfadd_vv_f32m1(l_center, r_center, vl);

                    vfloat32m1_t l_left = __riscv_vle32_v_f32m1(left_row + c - 1, vl);
                    vfloat32m1_t r_left = __riscv_vle32_v_f32m1(right_row + c - 1, vl);
                    vfloat32m1_t left_sum = __riscv_vfadd_vv_f32m1(l_left, r_left, vl);

                    vfloat32m1_t l_right = __riscv_vle32_v_f32m1(left_row + c + 1, vl);
                    vfloat32m1_t r_right = __riscv_vle32_v_f32m1(right_row + c + 1, vl);
                    vfloat32m1_t right_sum = __riscv_vfadd_vv_f32m1(l_right, r_right, vl);

                    vfloat32m1_t l_up = __riscv_vle32_v_f32m1(left_up + c, vl);
                    vfloat32m1_t r_up = __riscv_vle32_v_f32m1(right_up + c, vl);
                    vfloat32m1_t up_sum = __riscv_vfadd_vv_f32m1(l_up, r_up, vl);

                    vfloat32m1_t neighbor_sum = __riscv_vfadd_vv_f32m1(left_sum, right_sum, vl);
                    neighbor_sum = __riscv_vfadd_vv_f32m1(neighbor_sum, up_sum, vl);

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(center_sum, 0.75f, vl);
                    out = __riscv_vfmacc_vf_f32m1(out, 0.0625f, neighbor_sum, vl);
                    __riscv_vse32_v_f32m1(parent_row + c, out, vl);

                    c += (int)vl;
                }
            } else if (has_down) {
                while (c <= interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));

                    vfloat32m1_t l_center = __riscv_vle32_v_f32m1(left_row + c, vl);
                    vfloat32m1_t r_center = __riscv_vle32_v_f32m1(right_row + c, vl);
                    vfloat32m1_t center_sum = __riscv_vfadd_vv_f32m1(l_center, r_center, vl);

                    vfloat32m1_t l_left = __riscv_vle32_v_f32m1(left_row + c - 1, vl);
                    vfloat32m1_t r_left = __riscv_vle32_v_f32m1(right_row + c - 1, vl);
                    vfloat32m1_t left_sum = __riscv_vfadd_vv_f32m1(l_left, r_left, vl);

                    vfloat32m1_t l_right = __riscv_vle32_v_f32m1(left_row + c + 1, vl);
                    vfloat32m1_t r_right = __riscv_vle32_v_f32m1(right_row + c + 1, vl);
                    vfloat32m1_t right_sum = __riscv_vfadd_vv_f32m1(l_right, r_right, vl);

                    vfloat32m1_t l_down = __riscv_vle32_v_f32m1(left_down + c, vl);
                    vfloat32m1_t r_down = __riscv_vle32_v_f32m1(right_down + c, vl);
                    vfloat32m1_t down_sum = __riscv_vfadd_vv_f32m1(l_down, r_down, vl);

                    vfloat32m1_t neighbor_sum = __riscv_vfadd_vv_f32m1(left_sum, right_sum, vl);
                    neighbor_sum = __riscv_vfadd_vv_f32m1(neighbor_sum, down_sum, vl);

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(center_sum, 0.75f, vl);
                    out = __riscv_vfmacc_vf_f32m1(out, 0.0625f, neighbor_sum, vl);
                    __riscv_vse32_v_f32m1(parent_row + c, out, vl);

                    c += (int)vl;
                }
            } else {
                while (c <= interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));

                    vfloat32m1_t l_center = __riscv_vle32_v_f32m1(left_row + c, vl);
                    vfloat32m1_t r_center = __riscv_vle32_v_f32m1(right_row + c, vl);
                    vfloat32m1_t center_sum = __riscv_vfadd_vv_f32m1(l_center, r_center, vl);

                    vfloat32m1_t l_left = __riscv_vle32_v_f32m1(left_row + c - 1, vl);
                    vfloat32m1_t r_left = __riscv_vle32_v_f32m1(right_row + c - 1, vl);
                    vfloat32m1_t left_sum = __riscv_vfadd_vv_f32m1(l_left, r_left, vl);

                    vfloat32m1_t l_right = __riscv_vle32_v_f32m1(left_row + c + 1, vl);
                    vfloat32m1_t r_right = __riscv_vle32_v_f32m1(right_row + c + 1, vl);
                    vfloat32m1_t right_sum = __riscv_vfadd_vv_f32m1(l_right, r_right, vl);

                    vfloat32m1_t neighbor_sum = __riscv_vfadd_vv_f32m1(left_sum, right_sum, vl);

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(center_sum, 0.75f, vl);
                    out = __riscv_vfmacc_vf_f32m1(out, 0.0625f, neighbor_sum, vl);
                    __riscv_vse32_v_f32m1(parent_row + c, out, vl);

                    c += (int)vl;
                }
            }

            {
                int last = cols - 1;
                float center_sum = left_row[last] + right_row[last];
                float neighbor_sum = left_row[last - 1] + right_row[last - 1];
                if (has_up) {
                    neighbor_sum += left_up[last] + right_up[last];
                }
                if (has_down) {
                    neighbor_sum += left_down[last] + right_down[last];
                }
                parent_row[last] = 0.75f * center_sum + 0.0625f * neighbor_sum;
            }
        }
    }
}
