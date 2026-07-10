/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4997
 * Dataset record id: teacher::codenet_c3cfe973b572ac07_variant_b::grounded_direct_v1
 * sample_id: codenet_c3cfe973b572ac07_variant_b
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
int weave_matrix_blocks(const int *a, const int *b, int *out, int rows, int cols, int block_rows)
{
    if (a == 0 || b == 0 || out == 0 || rows <= 0 || cols <= 0 || block_rows <= 0) {
        return -1;
    }

    int temp1 = 0;
    int temp2 = 0;
    int out_row = 0;
    int take_a = 1;

    while (out_row < rows && (temp1 < rows || temp2 < rows)) {
        const int *src;
        int holder;
        int copied = 0;

        if ((take_a && temp1 < rows) || temp2 >= rows) {
            src = a;
            holder = temp1;
        } else {
            src = b;
            holder = temp2;
        }

        while (copied < block_rows && holder < rows && out_row < rows) {
            int c = 0;
            int src_base = holder * cols;
            int dst_base = out_row * cols;

            while (c < cols) {
                int center = src[src_base + c];
                int left = (c > 0) ? src[src_base + c - 1] : center;
                int right = (c + 1 < cols) ? src[src_base + c + 1] : center;
                int up = (holder > 0) ? src[(holder - 1) * cols + c] : center;
                int down = (holder + 1 < rows) ? src[(holder + 1) * cols + c] : center;

                out[dst_base + c] = center + (left + right + up + down - 4 * center) / 4;
                c++;
            }

            holder++;
            out_row++;
            copied++;
        }

        if (src == a) {
            temp1 = holder;
        } else {
            temp2 = holder;
        }

        if (temp1 >= rows && temp2 >= rows) {
            break;
        } else if (temp1 >= rows) {
            take_a = 0;
        } else if (temp2 >= rows) {
            take_a = 1;
        } else {
            take_a = 1 - take_a;
        }
    }

    return out_row;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weave_matrix_blocks(const int *a, const int *b, int *out, int rows, int cols, int block_rows)
{
    if (a == 0 || b == 0 || out == 0 || rows <= 0 || cols <= 0 || block_rows <= 0) {
        return -1;
    }

    int temp1 = 0;
    int temp2 = 0;
    int out_row = 0;
    int take_a = 1;

    while (out_row < rows && (temp1 < rows || temp2 < rows)) {
        const int *src;
        int holder;
        int copied = 0;

        if ((take_a && temp1 < rows) || temp2 >= rows) {
            src = a;
            holder = temp1;
        } else {
            src = b;
            holder = temp2;
        }

        while (copied < block_rows && holder < rows && out_row < rows) {
            const int *src_row = src + holder * cols;
            int *dst_row = out + out_row * cols;

            if (cols == 1) {
                int center = src_row[0];
                int left = center;
                int right = center;
                int up = (holder > 0) ? src[(holder - 1) * cols] : center;
                int down = (holder + 1 < rows) ? src[(holder + 1) * cols] : center;
                dst_row[0] = center + (left + right + up + down - 4 * center) / 4;
            } else {
                {
                    int c = 0;
                    int center = src_row[c];
                    int left = center;
                    int right = src_row[c + 1];
                    int up = (holder > 0) ? src[(holder - 1) * cols + c] : center;
                    int down = (holder + 1 < rows) ? src[(holder + 1) * cols + c] : center;
                    dst_row[c] = center + (left + right + up + down - 4 * center) / 4;
                }

                int c = 1;
                int interior_end = cols - 1;
                const int *up_row = (holder > 0) ? (src + (holder - 1) * cols) : src_row;
                const int *down_row =
                    (holder + 1 < rows) ? (src + (holder + 1) * cols) : src_row;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c - 1), vl);
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c + 1), vl);

                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up_row + c), vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(down_row + c), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);

                    vint32m1_t vcenter4 = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
                    vint32m1_t vnum = __riscv_vsub_vv_i32m1(vsum, vcenter4, vl);
                    vint32m1_t vq = __riscv_vdiv_vx_i32m1(vnum, 4, vl);
                    vint32m1_t vres = __riscv_vadd_vv_i32m1(vcenter, vq, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vres, vl);

                    c += (int)vl;
                }

                {
                    int c_last = cols - 1;
                    int center = src_row[c_last];
                    int left = src_row[c_last - 1];
                    int right = center;
                    int up = (holder > 0) ? src[(holder - 1) * cols + c_last] : center;
                    int down = (holder + 1 < rows) ? src[(holder + 1) * cols + c_last] : center;
                    dst_row[c_last] = center + (left + right + up + down - 4 * center) / 4;
                }
            }

            holder++;
            out_row++;
            copied++;
        }

        if (src == a) {
            temp1 = holder;
        } else {
            temp2 = holder;
        }

        if (temp1 >= rows && temp2 >= rows) {
            break;
        } else if (temp1 >= rows) {
            take_a = 0;
        } else if (temp2 >= rows) {
            take_a = 1;
        } else {
            take_a = 1 - take_a;
        }
    }

    return out_row;
}
