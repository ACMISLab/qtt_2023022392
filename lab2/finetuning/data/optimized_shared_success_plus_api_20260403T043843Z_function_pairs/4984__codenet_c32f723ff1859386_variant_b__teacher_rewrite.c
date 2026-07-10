/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4984
 * Dataset record id: teacher::codenet_c32f723ff1859386_variant_b::grounded_direct_v1
 * sample_id: codenet_c32f723ff1859386_variant_b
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
void matrix_row_partition_neighbor_accum(int *matrix, int rows, int cols, long long *left_accum, long long *right_accum) {
    if (!matrix || !left_accum || !right_accum || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int pivot = matrix[base + (cols >> 1)];
        int i = 0;
        int j = cols - 1;

        while (i <= j) {
            while (i < cols && matrix[base + i] < pivot) {
                i++;
            }
            while (j >= 0 && matrix[base + j] > pivot) {
                j--;
            }
            if (i <= j) {
                int tmp = matrix[base + i];
                matrix[base + i] = matrix[base + j];
                matrix[base + j] = tmp;
                i++;
                j--;
            }
        }

        int cut = i;
        if (cut < 0) {
            cut = 0;
        }
        if (cut > cols) {
            cut = cols;
        }

        long long left_sum = 0;
        long long right_sum = 0;
        int c = 0;

        while (c < cols) {
            int center = matrix[base + c];
            int up = (r > 0) ? matrix[(r - 1) * cols + c] : center;
            int down = (r + 1 < rows) ? matrix[(r + 1) * cols + c] : center;
            int left = (c > 0) ? matrix[base + c - 1] : center;
            int right = (c + 1 < cols) ? matrix[base + c + 1] : center;

            long long neighborhood = (long long)center * 2LL + up + down + left + right;
            if (c < cut) {
                left_sum += neighborhood;
            } else {
                right_sum += neighborhood;
            }
            c++;
        }

        left_accum[r] = left_sum;
        right_accum[r] = right_sum;
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_row_partition_neighbor_accum(int *matrix, int rows, int cols, long long *left_accum, long long *right_accum)
{
    if (!matrix || !left_accum || !right_accum || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int pivot = matrix[base + (cols >> 1)];
        int i = 0;
        int j = cols - 1;

        while (i <= j) {
            while (i < cols && matrix[base + i] < pivot) {
                i++;
            }
            while (j >= 0 && matrix[base + j] > pivot) {
                j--;
            }
            if (i <= j) {
                int tmp = matrix[base + i];
                matrix[base + i] = matrix[base + j];
                matrix[base + j] = tmp;
                i++;
                j--;
            }
        }

        int cut = i;
        if (cut < 0) {
            cut = 0;
        }
        if (cut > cols) {
            cut = cols;
        }

        long long left_sum = 0;
        long long right_sum = 0;

        int *row_ptr = matrix + base;
        int *up_ptr = (r > 0) ? (matrix + (r - 1) * cols) : row_ptr;
        int *down_ptr = (r + 1 < rows) ? (matrix + (r + 1) * cols) : row_ptr;
        if (cols == 1) {
            const long long center = (long long)row_ptr[0];
            const long long neighborhood =
                center * 2LL + (long long)up_ptr[0] + (long long)down_ptr[0] + center + center;
            if (0 < cut) {
                left_sum += neighborhood;
            } else {
                right_sum += neighborhood;
            }
        } else {
            const long long center0 = (long long)row_ptr[0];
            const long long neighborhood0 = center0 * 2LL + (long long)up_ptr[0] + (long long)down_ptr[0] + center0 +
                                            (long long)row_ptr[1];
            if (0 < cut) {
                left_sum += neighborhood0;
            } else {
                right_sum += neighborhood0;
            }

            const int last = cols - 1;
            const long long center_last = (long long)row_ptr[last];
            const long long neighborhood_last = center_last * 2LL + (long long)up_ptr[last] + (long long)down_ptr[last] +
                                                (long long)row_ptr[last - 1] + center_last;
            if (last < cut) {
                left_sum += neighborhood_last;
            } else {
                right_sum += neighborhood_last;
            }

            if (cols > 2) {
                const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
                vint64m2_t vleft = __riscv_vmv_v_x_i64m2(0, vlmax);
                vint64m2_t vright = __riscv_vmv_v_x_i64m2(0, vlmax);

                int c = 1;
                const int interior_end = cols - 1;
                while (c < interior_end) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    const vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    const vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr + c, vl);
                    const vint32m1_t vdown = __riscv_vle32_v_i32m1(down_ptr + c, vl);
                    const vint32m1_t vleft32 = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                    const vint32m1_t vright32 = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);

                    vint64m2_t vsum64 = __riscv_vwadd_vv_i64m2(vcenter, vup, vl);
                    vsum64 = __riscv_vadd_vv_i64m2(vsum64, __riscv_vwadd_vx_i64m2(vcenter, 0, vl), vl);
                    vsum64 = __riscv_vadd_vv_i64m2(vsum64, __riscv_vwadd_vx_i64m2(vdown, 0, vl), vl);
                    vsum64 = __riscv_vadd_vv_i64m2(vsum64, __riscv_vwadd_vx_i64m2(vleft32, 0, vl), vl);
                    vsum64 = __riscv_vadd_vv_i64m2(vsum64, __riscv_vwadd_vx_i64m2(vright32, 0, vl), vl);

                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
                    const vbool32_t m_left = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)cut, vl);
                    const vbool32_t m_right = __riscv_vmnot_m_b32(m_left, vl);

                    vleft = __riscv_vadd_vv_i64m2_m(m_left, vleft, vsum64, vl);
                    vright = __riscv_vadd_vv_i64m2_m(m_right, vright, vsum64, vl);

                    c += (int)vl;
                }

                __riscv_vsetvl_e64m2(vlmax);
                const vint64m1_t red_left =
                    __riscv_vredsum_vs_i64m2_i64m1(vleft, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                const vint64m1_t red_right =
                    __riscv_vredsum_vs_i64m2_i64m1(vright, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
                left_sum += __riscv_vmv_x_s_i64m1_i64(red_left);
                right_sum += __riscv_vmv_x_s_i64m1_i64(red_right);
            }
        }

        left_accum[r] = left_sum;
        right_accum[r] = right_sum;
        r++;
    }
}
