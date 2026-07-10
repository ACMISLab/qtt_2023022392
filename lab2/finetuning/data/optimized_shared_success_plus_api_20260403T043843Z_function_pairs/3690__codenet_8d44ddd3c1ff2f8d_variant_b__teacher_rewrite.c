/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3690
 * Dataset record id: teacher::codenet_8d44ddd3c1ff2f8d_variant_b::grounded_direct_v1
 * sample_id: codenet_8d44ddd3c1ff2f8d_variant_b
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
int extract_unique_row_neighborhood_sums(const int *matrix, int rows, int cols, int *unique_rows, int *sums) {
    int unique_count = 0;

    for (int r = 0; r < rows; ++r) {
        int is_duplicate = 0;

        for (int u = 0; u < unique_count; ++u) {
            int ref_row = unique_rows[u];
            int different = 0;

            for (int c = 0; c < cols; ++c) {
                if (matrix[r * cols + c] != matrix[ref_row * cols + c]) {
                    different = 1;
                    break;
                }
            }

            if (!different) {
                is_duplicate = 1;
                break;
            }
        }

        if (!is_duplicate) {
            unique_rows[unique_count] = r;

            int acc = 0;
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                int left = (c > 0) ? matrix[r * cols + (c - 1)] : center;
                int right = (c + 1 < cols) ? matrix[r * cols + (c + 1)] : center;
                int up = (r > 0) ? matrix[(r - 1) * cols + c] : center;
                int down = (r + 1 < rows) ? matrix[(r + 1) * cols + c] : center;

                acc += center + left + right + up + down;
            }

            sums[unique_count] = acc;
            ++unique_count;
        }
    }

    return unique_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_unique_row_neighborhood_sums(const int *matrix, int rows, int cols, int *unique_rows, int *sums)
{
    int unique_count = 0;

    for (int r = 0; r < rows; ++r) {
        int is_duplicate = 0;

        const int *row_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;

        for (int u = 0; u < unique_count; ++u) {
            int ref_row = unique_rows[u];
            const int *ref_ptr = matrix + (ptrdiff_t)ref_row * (ptrdiff_t)cols;

            int different = 0;
            for (int c = 0; c < cols; ++c) {
                if (row_ptr[c] != ref_ptr[c]) {
                    different = 1;
                    break;
                }
            }

            if (!different) {
                is_duplicate = 1;
                break;
            }
        }

        if (!is_duplicate) {
            unique_rows[unique_count] = r;

            int acc = 0;
            if (cols > 0) {
                const int *up_ptr =
                    (r > 0) ? (matrix + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols) : row_ptr;
                const int *down_ptr =
                    (r + 1 < rows) ? (matrix + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols) : row_ptr;

                {
                    int center0 = row_ptr[0];
                    int left0 = center0;
                    int right0 = (cols > 1) ? row_ptr[1] : center0;
                    int up0 = up_ptr[0];
                    int down0 = down_ptr[0];
                    acc += center0 + left0 + right0 + up0 + down0;
                }

                if (cols > 2) {
                    const int interior = cols - 2;
                    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    int c = 1;
                    for (; c + (int)vlmax <= cols - 1; c += (int)vlmax) {
                        const size_t vl = vlmax;

                        vint32m1_t v_center =
                            __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                        vint32m1_t v_left =
                            __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c - 1), vl);
                        vint32m1_t v_right =
                            __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + 1), vl);
                        vint32m1_t v_up =
                            __riscv_vle32_v_i32m1((const int32_t *)(up_ptr + c), vl);
                        vint32m1_t v_down =
                            __riscv_vle32_v_i32m1((const int32_t *)(down_ptr + c), vl);

                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_left, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);

                        vacc = __riscv_vadd_vv_i32m1(vacc, v_sum, vl);
                    }

                    for (; c < cols - 1; ++c) {
                        int center = row_ptr[c];
                        int left = row_ptr[c - 1];
                        int right = row_ptr[c + 1];
                        int up = up_ptr[c];
                        int down = down_ptr[c];
                        acc += center + left + right + up + down;
                    }

                    {
                        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                        vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                        int32_t partial = 0;
                        __riscv_vse32_v_i32m1(&partial, v_red, 1);
                        acc += (int)partial;
                    }
                }

                if (cols > 1) {
                    int last = cols - 1;
                    int centerL = row_ptr[last];
                    int leftL = row_ptr[last - 1];
                    int rightL = centerL;
                    int upL = up_ptr[last];
                    int downL = down_ptr[last];
                    acc += centerL + leftL + rightL + upL + downL;
                }
            }

            sums[unique_count] = acc;
            ++unique_count;
        }
    }

    return unique_count;
}
