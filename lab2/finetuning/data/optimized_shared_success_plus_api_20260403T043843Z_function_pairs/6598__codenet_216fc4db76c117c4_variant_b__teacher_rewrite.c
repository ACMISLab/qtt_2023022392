/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6598
 * Dataset record id: teacher::codenet_216fc4db76c117c4_variant_b::typed_lane_retry_v1
 * sample_id: codenet_216fc4db76c117c4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int max_cross_neighborhood_excluding_cell(const int *matrix, int rows, int cols, int skip_row, int skip_col) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int has_value = 0;
    int best_sum = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r == skip_row && c == skip_col) {
                continue;
            }

            int sum = matrix[r * cols + c];

            if (r > 0) {
                sum += matrix[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                sum += matrix[(r + 1) * cols + c];
            }
            if (c > 0) {
                sum += matrix[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                sum += matrix[r * cols + (c + 1)];
            }

            if (!has_value || sum > best_sum) {
                best_sum = sum;
                has_value = 1;
            }
        }
    }

    return has_value ? best_sum : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_cross_neighborhood_excluding_cell(const int *matrix, int rows, int cols, int skip_row, int skip_col)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int has_value = 0;
    int best_sum = 0;

    const int32_t i32_min = (int32_t)(-2147483647 - 1);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t v_best = __riscv_vmv_v_x_i32m1(i32_min, vlmax);

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;
        const int *up_ptr = (r > 0) ? (matrix + (r - 1) * cols) : 0;
        const int *down_ptr = (r + 1 < rows) ? (matrix + (r + 1) * cols) : 0;

        if (cols >= 3) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t v_sum = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + 1), vl);

                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                if (up_ptr != 0) {
                    vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(up_ptr + c), vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                }
                if (down_ptr != 0) {
                    vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(down_ptr + c), vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                }

                if (r == skip_row) {
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
                    vbool32_t m_keep = __riscv_vmsne_vx_u32m1_b32(vcol, (uint32_t)skip_col, vl);
                    v_sum = __riscv_vmerge_vxm_i32m1(v_sum, i32_min, m_keep, vl);
                }

                v_best = __riscv_vmax_vv_i32m1(v_best, v_sum, vl);
                c += (int)vl;
            }
        }

        {
            int c = 0;
            if (!(r == skip_row && c == skip_col)) {
                int sum = row_ptr[c];
                if (up_ptr != 0) sum += up_ptr[c];
                if (down_ptr != 0) sum += down_ptr[c];
                if (c + 1 < cols) sum += row_ptr[c + 1];
                if (!has_value || sum > best_sum) {
                    best_sum = sum;
                    has_value = 1;
                }
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            if (!(r == skip_row && c == skip_col)) {
                int sum = row_ptr[c];
                if (up_ptr != 0) sum += up_ptr[c];
                if (down_ptr != 0) sum += down_ptr[c];
                sum += row_ptr[c - 1];
                if (!has_value || sum > best_sum) {
                    best_sum = sum;
                    has_value = 1;
                }
            }
        }
    }

    {
        vint32m1_t v_init = __riscv_vmv_v_x_i32m1(i32_min, vlmax);
        vint32m1_t v_red = __riscv_vredmax_vs_i32m1_i32m1(v_best, v_init, vlmax);
        int best_vec = (int)__riscv_vmv_x_s_i32m1_i32(v_red);
        if (best_vec != (int)i32_min) {
            if (!has_value || best_vec > best_sum) {
                best_sum = best_vec;
                has_value = 1;
            }
        }
    }

    return has_value ? best_sum : 0;
}
