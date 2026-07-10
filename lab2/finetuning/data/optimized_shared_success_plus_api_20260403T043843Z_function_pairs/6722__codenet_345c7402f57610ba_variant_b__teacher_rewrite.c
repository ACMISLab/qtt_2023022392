/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6722
 * Dataset record id: teacher::codenet_345c7402f57610ba_variant_b::grounded_direct_v1
 * sample_id: codenet_345c7402f57610ba_variant_b
 * split: val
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
void redistribute_matrix_peaks(int *mat, int rows, int cols, int passes) {
    if (!mat || rows <= 0 || cols <= 0 || passes <= 0) {
        return;
    }

    for (int p = 0; p < passes; ++p) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            for (int c = cols - 1; c > 0; --c) {
                int idx = base + c;
                int left = idx - 1;
                if (mat[idx] > mat[left]) {
                    int t = mat[idx];
                    mat[idx] = mat[left];
                    mat[left] = t;
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int r = rows - 1; r > 0; --r) {
                int idx = r * cols + c;
                int up = idx - cols;
                if (mat[idx] > mat[up]) {
                    int t = mat[idx];
                    mat[idx] = mat[up];
                    mat[up] = t;
                }
            }
        }

        for (int r = 0; r + 1 < rows; r += 2) {
            int row0 = r * cols;
            int row1 = row0 + cols;
            for (int c = 0; c + 1 < cols; c += 2) {
                int i00 = row0 + c;
                int i01 = i00 + 1;
                int i10 = row1 + c;
                int i11 = i10 + 1;

                int block_sum = mat[i00] + mat[i01] + mat[i10] + mat[i11];
                int block_avg = (block_sum + 2) / 4;

                mat[i00] = (mat[i00] * 3 + block_avg) / 4;
                mat[i01] = (mat[i01] * 3 + block_avg) / 4;
                mat[i10] = (mat[i10] * 3 + block_avg) / 4;
                mat[i11] = (mat[i11] * 3 + block_avg) / 4;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void redistribute_matrix_peaks(int *mat, int rows, int cols, int passes)
{
    if (!mat || rows <= 0 || cols <= 0 || passes <= 0) {
        return;
    }

    for (int p = 0; p < passes; ++p) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            for (int c = cols - 1; c > 0; --c) {
                int idx = base + c;
                int left = idx - 1;
                if (mat[idx] > mat[left]) {
                    int t = mat[idx];
                    mat[idx] = mat[left];
                    mat[left] = t;
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            for (int r = rows - 1; r > 0; --r) {
                int idx = r * cols + c;
                int up = idx - cols;
                if (mat[idx] > mat[up]) {
                    int t = mat[idx];
                    mat[idx] = mat[up];
                    mat[up] = t;
                }
            }
        }

        for (int r = 0; r + 1 < rows; r += 2) {
            int row0 = r * cols;
            int row1 = row0 + cols;

            int32_t *p0 = (int32_t *)(mat + row0);
            int32_t *p1 = (int32_t *)(mat + row1);
            int blkcols = cols >> 1;

            for (int b = 0; b < blkcols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(blkcols - b));

                const int32_t *q0 = (const int32_t *)(p0 + (b * 2));
                const int32_t *q1 = (const int32_t *)(p1 + (b * 2));

                vint32m1x2_t r0 = __riscv_vlseg2e32_v_i32m1x2(q0, vl);
                vint32m1x2_t r1 = __riscv_vlseg2e32_v_i32m1x2(q1, vl);

                vint32m1_t v00 = __riscv_vget_v_i32m1x2_i32m1(r0, 0);
                vint32m1_t v01 = __riscv_vget_v_i32m1x2_i32m1(r0, 1);
                vint32m1_t v10 = __riscv_vget_v_i32m1x2_i32m1(r1, 0);
                vint32m1_t v11 = __riscv_vget_v_i32m1x2_i32m1(r1, 1);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v10, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v11, vl);
                sum = __riscv_vadd_vx_i32m1(sum, 2, vl);
                vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 4, vl);

                vint32m1_t t00 = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(v00, 3, vl), avg, vl);
                vint32m1_t t01 = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(v01, 3, vl), avg, vl);
                vint32m1_t t10 = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(v10, 3, vl), avg, vl);
                vint32m1_t t11 = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(v11, 3, vl), avg, vl);

                t00 = __riscv_vdiv_vx_i32m1(t00, 4, vl);
                t01 = __riscv_vdiv_vx_i32m1(t01, 4, vl);
                t10 = __riscv_vdiv_vx_i32m1(t10, 4, vl);
                t11 = __riscv_vdiv_vx_i32m1(t11, 4, vl);

                vint32m1x2_t o0 = (vint32m1x2_t){ t00, t01 };
                vint32m1x2_t o1 = (vint32m1x2_t){ t10, t11 };
                __riscv_vsseg2e32_v_i32m1x2((int32_t *)q0, o0, vl);
                __riscv_vsseg2e32_v_i32m1x2((int32_t *)q1, o1, vl);

                b += (int)vl;
            }
        }
    }
}
