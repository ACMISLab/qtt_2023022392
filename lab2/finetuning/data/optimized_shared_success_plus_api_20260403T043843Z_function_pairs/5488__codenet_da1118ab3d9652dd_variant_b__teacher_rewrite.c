/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5488
 * Dataset record id: teacher::codenet_da1118ab3d9652dd_variant_b::grounded_direct_v1
 * sample_id: codenet_da1118ab3d9652dd_variant_b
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
int partition_rows_and_edge_contrast(int *matrix, int rows, int cols, int threshold) {
    int r = 0;
    int contrast = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        int left = 0;
        int right = cols - 1;
        int base = r * cols;

        while (left <= right) {
            while (left <= right && matrix[base + left] < threshold) {
                left++;
            }
            while (left <= right && matrix[base + right] > threshold) {
                right--;
            }
            if (left <= right) {
                int tmp = matrix[base + left];
                matrix[base + left] = matrix[base + right];
                matrix[base + right] = tmp;
                left++;
                right--;
            }
        }

        r++;
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        int base = r * cols;

        while (c < cols - 1) {
            int center = matrix[base + c];
            int nsum = matrix[base - cols + c] + matrix[base + cols + c]
                     + matrix[base + c - 1] + matrix[base + c + 1];
            int diff = center * 4 - nsum;

            if (diff < 0) {
                diff = -diff;
            }

            contrast += diff;
            c++;
        }

        r++;
    }

    return contrast;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_rows_and_edge_contrast(int *matrix, int rows, int cols, int threshold)
{
    int r = 0;
    int contrast = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        int left = 0;
        int right = cols - 1;
        int base = r * cols;

        while (left <= right) {
            while (left <= right && matrix[base + left] < threshold) {
                left++;
            }
            while (left <= right && matrix[base + right] > threshold) {
                right--;
            }
            if (left <= right) {
                int tmp = matrix[base + left];
                matrix[base + left] = matrix[base + right];
                matrix[base + right] = tmp;
                left++;
                right--;
            }
        }

        r++;
    }

    if (rows < 3 || cols < 3) {
        return contrast;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        int base = r * cols;
        int *row_ptr = matrix + base;
        int *up_ptr = row_ptr - cols;
        int *down_ptr = row_ptr + cols;

        while (c < cols - 1) {
            size_t remaining = (size_t)((cols - 1) - c);
            size_t avl = remaining < (size_t)256 ? remaining : (size_t)256;
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + c, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + c, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);

            vint32m1_t vnsum = __riscv_vadd_vv_i32m1(vup, vdown, vl);
            vnsum = __riscv_vadd_vv_i32m1(vnsum, vleft, vl);
            vnsum = __riscv_vadd_vv_i32m1(vnsum, vright, vl);

            vint32m1_t vcenter4 = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcenter4, vnsum, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vmul_vx_i32m1(vdiff, -1, vl);
            vint32m1_t vabsdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vabsdiff, vl);

            c += (int)vl;
        }

        r++;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int contrast_tmp[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(contrast_tmp, vred, vl1);
    return contrast_tmp[0];
}
