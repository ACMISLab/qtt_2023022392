/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1660
 * Dataset record id: teacher::codenet_3b109d78164d7e75_variant_b::grounded_direct_v1
 * sample_id: codenet_3b109d78164d7e75_variant_b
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
void mirror_neighborhood_blend(const int *src, int *dst, int rows, int cols)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int mc = cols - 1 - c;
            int sum = src[r * cols + mc];
            int count = 1;

            if (r > 0) {
                sum += src[(r - 1) * cols + mc];
                count++;
            }
            if (r + 1 < rows) {
                sum += src[(r + 1) * cols + mc];
                count++;
            }
            if (mc > 0) {
                sum += src[r * cols + (mc - 1)];
                count++;
            }
            if (mc + 1 < cols) {
                sum += src[r * cols + (mc + 1)];
                count++;
            }

            dst[r * cols + c] = sum / count;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_neighborhood_blend(const int *src, int *dst, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return;

    const int32_t *s = (const int32_t *)src;
    int32_t *d = (int32_t *)dst;

    for (int r = 0; r < rows; r++) {
        const int row_off = r * cols;
        const int up_ok = (r > 0);
        const int down_ok = (r + 1 < rows);

        const int32_t *row = s + row_off;
        int32_t *out = d + row_off;
        const int32_t *up = up_ok ? (row - cols) : row;
        const int32_t *down = down_ok ? (row + cols) : row;

        {
            const int mc = cols - 1;
            int32_t sum = row[mc];
            int count = 1;
            if (up_ok) {
                sum += up[mc];
                count++;
            }
            if (down_ok) {
                sum += down[mc];
                count++;
            }
            if (cols > 1) {
                sum += row[mc - 1];
                count++;
            }
            out[0] = sum / count;
        }

        if (cols > 1) {
            const int mc = 0;
            int32_t sum = row[mc];
            int count = 1;
            if (up_ok) {
                sum += up[mc];
                count++;
            }
            if (down_ok) {
                sum += down[mc];
                count++;
            }
            sum += row[mc + 1];
            count++;
            out[cols - 1] = sum / count;
        }

        if (cols <= 2) continue;

        const int count_mid = 3 + up_ok + down_ok;
        const ptrdiff_t stride = (ptrdiff_t)-4;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            const int mc = cols - 1 - c;

            vint32m1_t vcenter = __riscv_vlse32_v_i32m1(row + mc, stride, vl);
            vint32m1_t vleft = __riscv_vlse32_v_i32m1(row + (mc - 1), stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(row + (mc + 1), stride, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            if (up_ok) {
                vint32m1_t vup = __riscv_vlse32_v_i32m1(up + mc, stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
            }
            if (down_ok) {
                vint32m1_t vdown = __riscv_vlse32_v_i32m1(down + mc, stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            }

            vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, (int32_t)count_mid, vl);
            __riscv_vse32_v_i32m1(out + c, vavg, vl);

            c += (int)vl;
        }
    }
}
