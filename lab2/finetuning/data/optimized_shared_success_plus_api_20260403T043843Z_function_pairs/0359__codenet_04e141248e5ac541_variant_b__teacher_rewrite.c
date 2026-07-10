/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0359
 * Dataset record id: teacher::codenet_04e141248e5ac541_variant_b::grounded_direct_v1
 * sample_id: codenet_04e141248e5ac541_variant_b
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
void reverse_neighborhood_average(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int ri = rows - 1 - i;
        for (int j = 0; j < cols; ++j) {
            int rj = cols - 1 - j;
            int sum = 0;
            int count = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = ri + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = rj + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++count;
                }
            }

            dst[i * stride + j] = (count > 0) ? (sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_neighborhood_average(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int);

    for (int i = 0; i < rows; ++i) {
        int ri = rows - 1 - i;
        int *dst_row = dst + i * stride;
        int j = 0;

        while (j < cols) {
            if (i > 0 && i < rows - 1 && cols > 2 && j == 1) {
                const int *row0 = src + (ri - 1) * stride;
                const int *row1 = src + ri * stride;
                const int *row2 = src + (ri + 1) * stride;

                while (j <= cols - 2) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));
                    int rj0 = cols - 1 - j;

                    vint32m1_t r0m = __riscv_vlse32_v_i32m1(row0 + (rj0 - 1), neg_byte_stride, vl);
                    vint32m1_t r00 = __riscv_vlse32_v_i32m1(row0 + rj0, neg_byte_stride, vl);
                    vint32m1_t r0p = __riscv_vlse32_v_i32m1(row0 + (rj0 + 1), neg_byte_stride, vl);

                    vint32m1_t r1m = __riscv_vlse32_v_i32m1(row1 + (rj0 - 1), neg_byte_stride, vl);
                    vint32m1_t r10 = __riscv_vlse32_v_i32m1(row1 + rj0, neg_byte_stride, vl);
                    vint32m1_t r1p = __riscv_vlse32_v_i32m1(row1 + (rj0 + 1), neg_byte_stride, vl);

                    vint32m1_t r2m = __riscv_vlse32_v_i32m1(row2 + (rj0 - 1), neg_byte_stride, vl);
                    vint32m1_t r20 = __riscv_vlse32_v_i32m1(row2 + rj0, neg_byte_stride, vl);
                    vint32m1_t r2p = __riscv_vlse32_v_i32m1(row2 + (rj0 + 1), neg_byte_stride, vl);

                    vint32m1_t sumv = __riscv_vadd_vv_i32m1(r0m, r00, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r0p, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r1m, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r10, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r1p, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r2m, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r20, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, r2p, vl);

                    vint32m1_t avgv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst_row + j), avgv, vl);

                    j += (int)vl;
                }
                continue;
            }

            int rj = cols - 1 - j;
            int sum = 0;
            int count = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = ri + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int *row_ptr = src + ni * stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = rj + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += row_ptr[nj];
                    ++count;
                }
            }

            dst_row[j] = (count > 0) ? (sum / count) : 0;
            ++j;
        }
    }
}
