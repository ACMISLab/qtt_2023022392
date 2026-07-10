/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3762
 * Dataset record id: teacher::codenet_909a27e9029326a5_variant_b::grounded_direct_v1
 * sample_id: codenet_909a27e9029326a5_variant_b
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
void build_blocked_masked_neighborhood(const int *matrix, int rows, int cols, int stride, unsigned char *mask, int *accum)
{
    if (matrix == 0 || mask == 0 || accum == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = matrix + (long long)r * stride;
        unsigned char *mask_row = mask + (long long)r * cols;
        int *acc_row = accum + (long long)r * cols;
        for (int c = 0; c < cols; ++c) {
            int v = src_row[c];
            mask_row[c] = (unsigned char)((v > 1 && (v & 1)) ? 1 : 0);
            acc_row[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long idx = (long long)r * cols + c;
            if (mask[idx] == 0) {
                continue;
            }

            long long av = matrix[(long long)r * stride + c];
            if (av < 0) {
                av = -av;
            }
            int step = (int)(av % 5) + 2;

            for (int cc = c + step; cc < cols; cc += step) {
                mask[(long long)r * cols + cc] = 0;
            }
            for (int rr = r + step; rr < rows; rr += step) {
                mask[(long long)rr * cols + c] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *src_row = matrix + (long long)rr * stride;
                        const unsigned char *mask_row = mask + (long long)rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            if (mask_row[cc]) {
                                sum += src_row[cc];
                            }
                        }
                    }

                    accum[(long long)r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_blocked_masked_neighborhood(const int *matrix, int rows, int cols, int stride, unsigned char *mask, int *accum)
{
    if (matrix == 0 || mask == 0 || accum == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = matrix + (long long)r * stride;
        unsigned char *mask_row = mask + (long long)r * cols;
        int *acc_row = accum + (long long)r * cols;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            vint32m4_t vsrc = __riscv_vle32_v_i32m4(src_row + c, vl);
            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4(acc_row + c, vzero, vl);

            vbool8_t m_gt1 = __riscv_vmsgt_vx_i32m4_b8(vsrc, 1, vl);
            vint32m4_t vand1 = __riscv_vand_vx_i32m4(vsrc, 1, vl);
            vbool8_t m_odd = __riscv_vmsne_vx_i32m4_b8(vand1, 0, vl);
            vbool8_t m = __riscv_vmand_mm_b8(m_gt1, m_odd, vl);

            size_t vl8 = __riscv_vsetvl_e8m1(vl);
            vuint8m1_t z8 = __riscv_vmv_v_x_u8m1(0, vl8);
            __riscv_vse8_v_u8m1(mask_row + c, z8, vl8);
            vuint8m1_t ones8 = __riscv_vmv_v_x_u8m1(1, vl8);
            __riscv_vse8_v_u8m1_m(m, mask_row + c, ones8, vl8);

            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long idx = (long long)r * cols + c;
            if (mask[idx] == 0) {
                continue;
            }

            long long av = matrix[(long long)r * stride + c];
            if (av < 0) {
                av = -av;
            }
            int step = (int)(av % 5) + 2;

            for (int cc = c + step; cc < cols; cc += step) {
                mask[(long long)r * cols + cc] = 0;
            }
            for (int rr = r + step; rr < rows; rr += step) {
                mask[(long long)rr * cols + c] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *src_row = matrix + (long long)rr * stride;
                        const unsigned char *mask_row = mask + (long long)rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            if (mask_row[cc]) {
                                sum += src_row[cc];
                            }
                        }
                    }

                    accum[(long long)r * cols + c] = sum;
                }
            }
        }
    }
}
