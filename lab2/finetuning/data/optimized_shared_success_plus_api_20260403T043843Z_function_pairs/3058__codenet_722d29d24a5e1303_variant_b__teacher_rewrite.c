/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3058
 * Dataset record id: teacher::codenet_722d29d24a5e1303_variant_b::grounded_direct_v1
 * sample_id: codenet_722d29d24a5e1303_variant_b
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
void mirror_neighborhood_average(const int *src, int *dst, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int mirrored_c = cols - 1 - c;
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = mirrored_c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[row_base + cc];
                    ++count;
                }
            }

            dst[r * cols + c] = (count > 0) ? (sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_neighborhood_average(const int *src, int *dst, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int sum_buf[cols];
        int count_buf[cols];

        int j0 = 0;
        while (j0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(sum_buf + j0), vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(count_buf + j0), vz, vl);
            j0 += (int)vl;
        }

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            int row_base = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int start = (dc < 0) ? -dc : 0;
                int end = cols - ((dc > 0) ? dc : 0);
                int j = start;

                while (j < end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + row_base + j + dc), vl);
                    vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(sum_buf + j), vl);
                    vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(count_buf + j), vl);

                    vsum = __riscv_vadd_vv_i32m1(vsum, vsrc, vl);
                    vcnt = __riscv_vadd_vx_i32m1(vcnt, 1, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(sum_buf + j), vsum, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(count_buf + j), vcnt, vl);

                    j += (int)vl;
                }
            }
        }

        int out_base = r * cols;
        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(sum_buf + j), vl);
            vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(count_buf + j), vl);
            vint32m1_t vavg = __riscv_vdiv_vv_i32m1(vsum, vcnt, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(dst + out_base + (cols - 1 - j)), neg_stride, vavg, vl);
            j += (int)vl;
        }
    }
}
