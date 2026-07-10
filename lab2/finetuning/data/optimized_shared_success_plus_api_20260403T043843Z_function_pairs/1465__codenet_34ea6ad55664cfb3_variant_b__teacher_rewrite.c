/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1465
 * Dataset record id: teacher::codenet_34ea6ad55664cfb3_variant_b::grounded_direct_v1
 * sample_id: codenet_34ea6ad55664cfb3_variant_b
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
void box3x3_block_sum_u8(const unsigned char *src, unsigned short *dst, int rows, int cols, int src_stride, int dst_stride) {
    const int block_h = 8;
    const int block_w = 8;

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
                int r0 = r - 1;
                int r1 = r + 1;
                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }

                const unsigned char *row0 = src + r0 * src_stride;
                const unsigned char *row1 = src + r * src_stride;
                const unsigned char *row2 = src + r1 * src_stride;
                unsigned short *out_row = dst + r * dst_stride;

                for (int c = bc; c < c_end; ++c) {
                    int c0 = c - 1;
                    int c1 = c + 1;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    unsigned int sum = 0;
                    sum += row0[c0] + row0[c] + row0[c1];
                    sum += row1[c0] + row1[c] + row1[c1];
                    sum += row2[c0] + row2[c] + row2[c1];

                    out_row[c] = (unsigned short)sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void box3x3_block_sum_u8(const unsigned char *src, unsigned short *dst, int rows, int cols, int src_stride, int dst_stride)
{
    const int block_h = 8;
    const int block_w = 8;

    if (rows <= 0 || cols <= 0) {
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
                int r0 = r - 1;
                int r1 = r + 1;
                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }

                const unsigned char *row0 = src + r0 * src_stride;
                const unsigned char *row1 = src + r * src_stride;
                const unsigned char *row2 = src + r1 * src_stride;
                unsigned short *out_row = dst + r * dst_stride;

                int c = bc;
                int handled_first = 0;
                if (c < c_end && c == 0) {
                    const int c0 = 0;
                    const int c1 = (cols > 1) ? 1 : 0;

                    unsigned int sum = 0;
                    sum += row0[c0] + row0[c] + row0[c1];
                    sum += row1[c0] + row1[c] + row1[c1];
                    sum += row2[c0] + row2[c] + row2[c1];
                    out_row[c] = (unsigned short)sum;
                    ++c;
                    handled_first = 1;
                }

                const int last_col = cols - 1;
                const int need_last = (c_end - 1 == last_col) && !(handled_first && last_col == 0);
                const int c_vec_end = need_last ? last_col : c_end;

                while (c < c_vec_end) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)(c_vec_end - c));

                    vuint8m1_t r0l = __riscv_vle8_v_u8m1(row0 + c - 1, vl);
                    vuint8m1_t r0c = __riscv_vle8_v_u8m1(row0 + c, vl);
                    vuint8m1_t r0r = __riscv_vle8_v_u8m1(row0 + c + 1, vl);
                    vuint8m1_t r1l = __riscv_vle8_v_u8m1(row1 + c - 1, vl);
                    vuint8m1_t r1c = __riscv_vle8_v_u8m1(row1 + c, vl);
                    vuint8m1_t r1r = __riscv_vle8_v_u8m1(row1 + c + 1, vl);
                    vuint8m1_t r2l = __riscv_vle8_v_u8m1(row2 + c - 1, vl);
                    vuint8m1_t r2c = __riscv_vle8_v_u8m1(row2 + c, vl);
                    vuint8m1_t r2r = __riscv_vle8_v_u8m1(row2 + c + 1, vl);

                    vuint16m2_t sum = __riscv_vzext_vf2_u16m2(r0l, vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r0c, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r0r, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r1l, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r1c, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r1r, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r2l, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r2c, vl), vl);
                    sum = __riscv_vadd_vv_u16m2(sum, __riscv_vzext_vf2_u16m2(r2r, vl), vl);

                    __riscv_vse16_v_u16m2(out_row + c, sum, vl);
                    c += (int)vl;
                }

                if (need_last) {
                    const int col = last_col;
                    const int c0 = col - 1;

                    unsigned int sum = 0;
                    sum += row0[c0] + row0[col] + row0[col];
                    sum += row1[c0] + row1[col] + row1[col];
                    sum += row2[c0] + row2[col] + row2[col];
                    out_row[col] = (unsigned short)sum;
                }
            }
        }
    }
}
