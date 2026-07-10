/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2882
 * Dataset record id: teacher::codenet_6a139fc0237a8a43_variant_b::grounded_direct_v1
 * sample_id: codenet_6a139fc0237a8a43_variant_b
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
void merge_rows_with_neighbor_sum(int rows, int cols, const int left[rows][cols], const int right[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prev_row[2 * cols];
    int curr_row[2 * cols];
    int has_prev = 0;
    int r = 0;

    while (r < rows) {
        int i = 0;
        int j = 0;
        int k = 0;

        while (i < cols && j < cols) {
            if (left[r][i] <= right[r][j]) {
                curr_row[k++] = left[r][i++];
            } else {
                curr_row[k++] = right[r][j++];
            }
        }

        while (i < cols) {
            curr_row[k++] = left[r][i++];
        }

        while (j < cols) {
            curr_row[k++] = right[r][j++];
        }

        int c = 0;
        while (c < cols) {
            int p = c << 1;
            int sum = curr_row[p];

            if (p > 0) {
                sum += curr_row[p - 1];
            }
            if (p + 1 < k) {
                sum += curr_row[p + 1];
            }
            if (p + 2 < k) {
                sum += curr_row[p + 2];
            }

            if (has_prev) {
                sum += prev_row[p];
                if (p + 1 < 2 * cols) {
                    sum += prev_row[p + 1];
                }
            }

            out[r][c] = sum;
            c++;
        }

        int t = 0;
        while (t < k) {
            prev_row[t] = curr_row[t];
            t++;
        }

        has_prev = 1;
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_rows_with_neighbor_sum(int rows, int cols, const int left[rows][cols], const int right[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prev_row[2 * cols];
    int curr_row[2 * cols];

    int has_prev = 0;
    int r = 0;

    while (r < rows) {
        int i = 0;
        int j = 0;
        int k = 0;

        while (i < cols && j < cols) {
            if (left[r][i] <= right[r][j]) {
                curr_row[k++] = left[r][i++];
            } else {
                curr_row[k++] = right[r][j++];
            }
        }
        while (i < cols) {
            curr_row[k++] = left[r][i++];
        }
        while (j < cols) {
            curr_row[k++] = right[r][j++];
        }

        int c = 0;
        ptrdiff_t neighbor_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            const int32_t *currp = (const int32_t *)(curr_row + (c << 1));
            vint32m1_t vcenter = __riscv_vlse32_v_i32m1(currp, neighbor_stride, vl);
            vint32m1_t vright1 = __riscv_vlse32_v_i32m1(currp + 1, neighbor_stride, vl);

            vint32m1_t vleft = (c == 0) ? __riscv_vslide1up_vx_i32m1(vright1, 0, vl)
                                        : __riscv_vlse32_v_i32m1(currp - 1, neighbor_stride, vl);

            vint32m1_t vright2 =
                (c + (int)vl == cols) ? __riscv_vslide1down_vx_i32m1(vcenter, 0, vl)
                                      : __riscv_vlse32_v_i32m1(currp + 2, neighbor_stride, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright2, vl);

            if (has_prev) {
                const int32_t *prevp = (const int32_t *)(prev_row + (c << 1));
                vint32m1_t vprev0 = __riscv_vlse32_v_i32m1(prevp, neighbor_stride, vl);
                vint32m1_t vprev1 = __riscv_vlse32_v_i32m1(prevp + 1, neighbor_stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vprev0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vprev1, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out[r] + c), vsum, vl);
            c += (int)vl;
        }

        int t = 0;
        while (t < 2 * cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(2 * cols - t));
            vint32m1_t vrow = __riscv_vle32_v_i32m1(curr_row + t, vl);
            __riscv_vse32_v_i32m1(prev_row + t, vrow, vl);
            t += (int)vl;
        }

        has_prev = 1;
        r++;
    }
}
