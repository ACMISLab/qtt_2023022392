/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6448
 * Dataset record id: teacher::codenet_874e1faebefe3554_variant_b::signature_locked_retry_v1
 * sample_id: codenet_874e1faebefe3554_variant_b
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
void apply_blocked_neighbor_accumulate(int *acc, const int *src, int rows, int cols, int stride, int block_h, int block_w, int bias) {
    if (!acc || !src || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_off = r * stride;
                int up_off = (r > 0) ? (r - 1) * stride : row_off;
                int dn_off = (r + 1 < rows) ? (r + 1) * stride : row_off;

                for (int c = bc; c < c_end; ++c) {
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;

                    int neighborhood = src[up_off + c] + src[dn_off + c] + src[row_off + left] + src[row_off + right];
                    int updated = acc[row_off + c] + neighborhood + bias;
                    if (updated < 0) {
                        updated = 0;
                    }
                    acc[row_off + c] = updated;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_blocked_neighbor_accumulate(int *acc, const int *src, int rows, int cols, int stride, int block_h, int block_w, int bias)
{
    if (!acc || !src || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    (void)block_h;
    (void)block_w;

    for (int r = 0; r < rows; ++r) {
        const int row_off = r * stride;
        const int up_off = (r > 0) ? (r - 1) * stride : row_off;
        const int dn_off = (r + 1 < rows) ? (r + 1) * stride : row_off;

        if (cols == 1) {
            const int neighborhood = src[up_off] + src[dn_off] + src[row_off] + src[row_off];
            int updated = acc[row_off] + neighborhood + bias;
            if (updated < 0) {
                updated = 0;
            }
            acc[row_off] = updated;
            continue;
        }

        {
            const int c = 0;
            const int neighborhood = src[up_off + c] + src[dn_off + c] + src[row_off + c] + src[row_off + c + 1];
            int updated = acc[row_off + c] + neighborhood + bias;
            if (updated < 0) {
                updated = 0;
            }
            acc[row_off + c] = updated;
        }

        for (int c = 1; c < cols - 1;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const vint32m1_t vup = __riscv_vle32_v_i32m1(src + up_off + c, vl);
            const vint32m1_t vdn = __riscv_vle32_v_i32m1(src + dn_off + c, vl);
            const vint32m1_t vlft = __riscv_vle32_v_i32m1(src + row_off + c - 1, vl);
            const vint32m1_t vrgt = __riscv_vle32_v_i32m1(src + row_off + c + 1, vl);
            const vint32m1_t vacc = __riscv_vle32_v_i32m1(acc + row_off + c, vl);

            vint32m1_t vnei = __riscv_vadd_vv_i32m1(vup, vdn, vl);
            vnei = __riscv_vadd_vv_i32m1(vnei, vlft, vl);
            vnei = __riscv_vadd_vv_i32m1(vnei, vrgt, vl);

            vint32m1_t vupd = __riscv_vadd_vv_i32m1(vacc, vnei, vl);
            vupd = __riscv_vadd_vx_i32m1(vupd, bias, vl);

            const vint32m1_t vclamped = __riscv_vmax_vx_i32m1(vupd, 0, vl);
            __riscv_vse32_v_i32m1(acc + row_off + c, vclamped, vl);

            c += (int)vl;
        }

        {
            const int c = cols - 1;
            const int neighborhood = src[up_off + c] + src[dn_off + c] + src[row_off + c - 1] + src[row_off + c];
            int updated = acc[row_off + c] + neighborhood + bias;
            if (updated < 0) {
                updated = 0;
            }
            acc[row_off + c] = updated;
        }
    }
}
