/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6762
 * Dataset record id: teacher::codenet_4278449af397996f_variant_b::grounded_direct_v1
 * sample_id: codenet_4278449af397996f_variant_b
 * split: val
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
int compute_empty_neighbor_matrix(const char *grid, int rows, int cols, int stride, int *out, int out_stride)
{
    if (!grid || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return -1;
    }

    int block_r = 0;
    while (block_r < rows) {
        int block_c = 0;
        int r_end = block_r + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        while (block_c < cols) {
            int c_end = block_c + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = block_r;
            while (r < r_end) {
                int c = block_c;
                while (c < c_end) {
                    int neighbors = 0;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    char v = *(grid + rr * stride + cc);
                                    if (v == ' ') {
                                        neighbors++;
                                    }
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    *(out + r * out_stride + c) = neighbors;
                    c++;
                }
                r++;
            }

            block_c += 4;
        }

        block_r += 2;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_empty_neighbor_matrix(const char *grid, int rows, int cols, int stride, int *out, int out_stride)
{
    if (!grid || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint16m2_t acc = __riscv_vmv_v_x_u16m2(0, vl);
            vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
            vuint8m1_t vone8 = __riscv_vmv_v_x_u8m1(1, vl);

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const unsigned char *rowp = (const unsigned char *)(grid + (ptrdiff_t)rr * stride + c);

                vuint8m1_t center = __riscv_vle8_v_u8m1(rowp, vl);
                unsigned char left_scalar = (c > 0) ? rowp[-1] : 0;
                unsigned char right_scalar = ((size_t)c + vl < (size_t)cols) ? rowp[vl] : 0;

                vuint8m1_t left = __riscv_vslide1up_vx_u8m1(center, left_scalar, vl);
                vuint8m1_t right = __riscv_vslide1down_vx_u8m1(center, right_scalar, vl);

                vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(left, (unsigned char)' ', vl);
                vuint8m1_t inc0 = __riscv_vmerge_vvm_u8m1(vzero8, vone8, m0, vl);
                acc = __riscv_vadd_vv_u16m2(acc, __riscv_vwaddu_vx_u16m2(inc0, 0, vl), vl);

                vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(center, (unsigned char)' ', vl);
                vuint8m1_t inc1 = __riscv_vmerge_vvm_u8m1(vzero8, vone8, m1, vl);
                acc = __riscv_vadd_vv_u16m2(acc, __riscv_vwaddu_vx_u16m2(inc1, 0, vl), vl);

                vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(right, (unsigned char)' ', vl);
                vuint8m1_t inc2 = __riscv_vmerge_vvm_u8m1(vzero8, vone8, m2, vl);
                acc = __riscv_vadd_vv_u16m2(acc, __riscv_vwaddu_vx_u16m2(inc2, 0, vl), vl);
            }

            vuint32m4_t acc32 = __riscv_vwaddu_vx_u32m4(acc, 0, vl);
            __riscv_vse32_v_u32m4((unsigned int *)(out + (ptrdiff_t)r * out_stride + c), acc32, vl);
            c += (int)vl;
        }
    }

    return 0;
}
