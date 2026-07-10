/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2491
 * Dataset record id: teacher::codenet_5a22f4210f83d068_variant_b::grounded_direct_v1
 * sample_id: codenet_5a22f4210f83d068_variant_b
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
int max_nonzero_submatrix_area(const int *matrix, int rows, int cols, int *height, int *index_stack) {
    int r = 0;
    int best = 0;

    if (!matrix || !height || !index_stack || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        int c = 0;
        while (c < cols) {
            height[c] = 0;
            c++;
        }
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int v = matrix[r * cols + c];
            if (v != 0) {
                height[c] += 1;
            } else {
                height[c] = 0;
            }
            c++;
        }

        {
            int top = -1;
            c = 0;
            while (c <= cols) {
                int current_height = (c == cols) ? 0 : height[c];
                while (top >= 0 && current_height <= height[index_stack[top]]) {
                    int h = height[index_stack[top]];
                    int left;
                    int width;
                    int area;

                    top--;
                    left = (top >= 0) ? (index_stack[top] + 1) : 0;
                    width = c - left;
                    area = h * width;
                    if (area > best) {
                        best = area;
                    }
                }
                top++;
                index_stack[top] = c;
                c++;
            }
        }

        r++;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_nonzero_submatrix_area(const int *matrix, int rows, int cols, int *height, int *index_stack)
{
    int r = 0;
    int best = 0;

    if (!matrix || !height || !index_stack || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        size_t c = 0;
        size_t cols_sz = (size_t)cols;
        while (c < cols_sz) {
            size_t vl = __riscv_vsetvl_e32m1(cols_sz - c);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(height + c, vz, vl);
            c += vl;
        }
    }

    while (r < rows) {
        size_t cols_sz = (size_t)cols;
        const int *row_ptr = matrix + (size_t)r * cols_sz;
        size_t c = 0;

        while (c < cols_sz) {
            size_t vl = __riscv_vsetvl_e32m1(cols_sz - c);
            vint32m1_t vmat = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vh = __riscv_vle32_v_i32m1(height + c, vl);
            vint32m1_t vinc = __riscv_vadd_vx_i32m1(vh, 1, vl);
            vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vmat, 0, vl);
            vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vinc, 0, m_zero, vl);
            __riscv_vse32_v_i32m1(height + c, vnew, vl);
            c += vl;
        }

        {
            int top = -1;
            int cc = 0;
            while (cc <= cols) {
                int current_height = (cc == cols) ? 0 : height[cc];
                while (top >= 0 && current_height <= height[index_stack[top]]) {
                    int h = height[index_stack[top]];
                    int left;
                    int width;
                    int area;

                    top--;
                    left = (top >= 0) ? (index_stack[top] + 1) : 0;
                    width = cc - left;
                    area = h * width;
                    if (area > best) {
                        best = area;
                    }
                }
                top++;
                index_stack[top] = cc;
                cc++;
            }
        }

        r++;
    }

    return best;
}
