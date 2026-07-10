/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2006
 * Dataset record id: teacher::codenet_48ca0c882defa7c8_variant_b::grounded_direct_v1
 * sample_id: codenet_48ca0c882defa7c8_variant_b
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
void merge_row_halves_and_stencil(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prev_row[cols];
    int j = 0;
    while (j < cols) {
        prev_row[j] = 0;
        j++;
    }

    for (int i = 0; i < rows; ++i) {
        int merged[cols];
        int mid = (cols - 1) / 2;
        int p1 = 0;
        int p2 = mid + 1;
        int c = 0;

        while (p1 <= mid && p2 < cols) {
            if (src[i][p1] <= src[i][p2]) {
                merged[c++] = src[i][p1++];
            } else {
                merged[c++] = src[i][p2++];
            }
        }

        while (p1 <= mid) {
            merged[c++] = src[i][p1++];
        }

        while (p2 < cols) {
            merged[c++] = src[i][p2++];
        }

        int block = 0;
        while (block < cols) {
            int end = block + 8;
            if (end > cols) {
                end = cols;
            }

            int k = block;
            while (k < end) {
                int center = merged[k];
                int left = (k > 0) ? merged[k - 1] : center;
                int right = (k + 1 < cols) ? merged[k + 1] : center;
                int up = (i > 0) ? prev_row[k] : center;
                dst[i][k] = left + center + right + up;
                k++;
            }

            block = end;
        }

        j = 0;
        while (j < cols) {
            prev_row[j] = merged[j];
            j++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_row_halves_and_stencil(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prev_row[cols];
    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev_row + j, vzero, vl);
        j += (int)vl;
    }

    for (int i = 0; i < rows; ++i) {
        const int *src_row = src[i];
        int *dst_row = dst[i];

        int merged[cols];
        int mid = (cols - 1) / 2;
        int p1 = 0;
        int p2 = mid + 1;
        int c = 0;

        while (p1 <= mid && p2 < cols) {
            int v1 = src_row[p1];
            int v2 = src_row[p2];
            if (v1 <= v2) {
                merged[c++] = v1;
                p1++;
            } else {
                merged[c++] = v2;
                p2++;
            }
        }
        while (p1 <= mid) {
            merged[c++] = src_row[p1++];
        }
        while (p2 < cols) {
            merged[c++] = src_row[p2++];
        }

        if (cols == 1) {
            int center = merged[0];
            int up = (i > 0) ? prev_row[0] : center;
            dst_row[0] = center + center + center + up;
        } else {
            {
                int center = merged[0];
                int right = merged[1];
                int up = (i > 0) ? prev_row[0] : center;
                dst_row[0] = center + center + right + up;
            }

            if (cols > 2) {
                int idx = 1;
                int last = cols - 1;

                while (idx < last) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(last - idx));
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(merged + idx - 1, vl);
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(merged + idx, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(merged + idx + 1, vl);

                    vint32m1_t vup;
                    if (i > 0) {
                        vup = __riscv_vle32_v_i32m1(prev_row + idx, vl);
                    } else {
                        vup = vcenter;
                    }

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vcenter, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    __riscv_vse32_v_i32m1(dst_row + idx, vsum, vl);
                    idx += (int)vl;
                }
            }

            {
                int last = cols - 1;
                int center = merged[last];
                int left = merged[last - 1];
                int up = (i > 0) ? prev_row[last] : center;
                dst_row[last] = left + center + center + up;
            }
        }

        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(merged + j, vl);
            __riscv_vse32_v_i32m1(prev_row + j, v, vl);
            j += (int)vl;
        }
    }
}
