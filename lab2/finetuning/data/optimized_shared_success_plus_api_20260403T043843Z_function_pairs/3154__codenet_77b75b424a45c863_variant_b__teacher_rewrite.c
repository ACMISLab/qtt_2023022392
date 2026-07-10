/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3154
 * Dataset record id: teacher::codenet_77b75b424a45c863_variant_b::grounded_direct_v1
 * sample_id: codenet_77b75b424a45c863_variant_b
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
int fill_first_zero_by_neighbor_mean(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    int br, bc, r, c;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }
            for (r = br; r < r_end; ++r) {
                int row_base = r * stride;
                for (c = bc; c < c_end; ++c) {
                    dst[row_base + c] = src[row_base + c];
                }
            }
        }
    }

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }
            for (r = br; r < r_end; ++r) {
                int row_base = r * stride;
                for (c = bc; c < c_end; ++c) {
                    if (dst[row_base + c] == 0) {
                        long sum = 0;
                        int count = 0;
                        int rr, cc;

                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols || (rr == r && cc == c)) {
                                    continue;
                                }
                                sum += src[rr * stride + cc];
                                ++count;
                            }
                        }

                        dst[row_base + c] = (count > 0) ? (int)(sum / count) : 0;
                        return 1;
                    }
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_first_zero_by_neighbor_mean(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w)
{
    int br, bc, r, c;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int found_r = -1;
    int found_c = -1;

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }
        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }
            for (r = br; r < r_end; ++r) {
                int row_base = r * stride;
                int base = row_base + bc;
                int count = c_end - bc;
                int i = 0;
                while (i < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                    vint32m1_t v = __riscv_vle32_v_i32m1(src + base + i, vl);
                    __riscv_vse32_v_i32m1(dst + base + i, v, vl);

                    if (found_r < 0) {
                        vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                        long first = __riscv_vfirst_m_b32(is_zero, vl);
                        if (first >= 0) {
                            found_r = r;
                            found_c = bc + i + (int)first;
                        }
                    }

                    i += (int)vl;
                }
            }
        }
    }

    if (found_r >= 0) {
        long sum = 0;
        int cnt = 0;
        int rr, cc;

        for (rr = found_r - 1; rr <= found_r + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (cc = found_c - 1; cc <= found_c + 1; ++cc) {
                if (cc < 0 || cc >= cols || (rr == found_r && cc == found_c)) {
                    continue;
                }
                sum += src[rr * stride + cc];
                ++cnt;
            }
        }

        dst[found_r * stride + found_c] = (cnt > 0) ? (int)(sum / cnt) : 0;
        return 1;
    }

    return 0;
}
