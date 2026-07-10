/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6982
 * Dataset record id: teacher::codenet_9cd3863daf028468_variant_b::grounded_direct_v1
 * sample_id: codenet_9cd3863daf028468_variant_b
 * split: val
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
void digit_neighborhood_score(const int *matrix, int *scores, int rows, int cols) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int r_start = (i > 0) ? (i - 1) : i;
            int r_end = (i + 1 < rows) ? (i + 1) : i;
            int c_start = (j > 0) ? (j - 1) : j;
            int c_end = (j + 1 < cols) ? (j + 1) : j;
            int total = 0;

            int r = r_start;
            while (r <= r_end) {
                int c = c_start;
                while (c <= c_end) {
                    int v = matrix[r * cols + c];
                    unsigned int u = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                    int digits = 1;

                    while (u >= 10u) {
                        u /= 10u;
                        digits++;
                    }

                    total += digits;
                    c++;
                }
                r++;
            }

            scores[i * cols + j] = total;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_neighborhood_score(const int *matrix, int *scores, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int i = 0;
    while (i < rows) {
        int rows_to_use[3];
        int row_count = 0;
        int r_start = (i > 0) ? (i - 1) : i;
        int r_end = (i + 1 < rows) ? (i + 1) : i;

        int r = r_start;
        while (r <= r_end) {
            rows_to_use[row_count++] = r;
            r++;
        }

        int out_base = i * cols;

        int jz = 0;
        while (jz < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - jz));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(scores + out_base + jz), vzero, vl);
            jz += (int)vl;
        }

        int digits_row[cols];

        int k = 0;
        while (k < row_count) {
            int rr = rows_to_use[k];
            int in_base = rr * cols;

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(matrix + in_base + c), vl);

                vint32m1_t sign = __riscv_vsra_vx_i32m1(x, 31, vl);
                vint32m1_t mag = __riscv_vxor_vv_i32m1(x, sign, vl);
                mag = __riscv_vsub_vv_i32m1(mag, sign, vl);

                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;

                m = __riscv_vmsge_vx_i32m1_b32(mag, 10, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 100, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 1000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 10000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 100000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 1000000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 10000000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 100000000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);
                m = __riscv_vmsge_vx_i32m1_b32(mag, 1000000000, vl);
                digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero32, 1, m, vl), vl);

                vbool32_t mintmin = __riscv_vmseq_vx_i32m1_b32(x, (int)0x80000000u, vl);
                digits = __riscv_vmerge_vxm_i32m1(digits, 10, mintmin, vl);

                __riscv_vse32_v_i32m1((int32_t *)(digits_row + c), digits, vl);
                c += (int)vl;
            }

            if (cols == 1) {
                scores[out_base] += digits_row[0];
            } else {
                int last = cols - 1;
                scores[out_base] += digits_row[0] + digits_row[1];
                scores[out_base + last] += digits_row[last - 1] + digits_row[last];

                int j = 1;
                while (j < last) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(last - j));
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(digits_row + j - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(digits_row + j), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(digits_row + j + 1), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)(scores + out_base + j), vl);
                    vint32m1_t vnew = __riscv_vadd_vv_i32m1(vold, vsum, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(scores + out_base + j), vnew, vl);

                    j += (int)vl;
                }
            }

            k++;
        }

        i++;
    }
}
