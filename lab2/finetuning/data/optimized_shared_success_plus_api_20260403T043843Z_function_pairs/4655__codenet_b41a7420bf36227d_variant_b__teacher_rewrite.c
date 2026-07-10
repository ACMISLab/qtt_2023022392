/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4655
 * Dataset record id: teacher::codenet_b41a7420bf36227d_variant_b::grounded_direct_v1
 * sample_id: codenet_b41a7420bf36227d_variant_b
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
int build_factorial_neighborhood_map(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int checksum = 0;

    for (int r = 0; r < rows; ++r) {
        int src_row = r * src_stride;
        int dst_row = r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            int v = src[src_row + c];
            if (v < 0) {
                v = -v;
            }
            int digit = v % 10;
            int fact = 1;
            for (int i = 2; i <= digit; ++i) {
                fact *= i;
            }
            dst[dst_row + c] = fact;
        }
    }

    for (int rb = 1; rb < rows - 1; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int cb = 1; cb < cols - 1; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int base = (r + dr) * src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int value = src[base + (c + dc)];
                            if (value < 0) {
                                value = -value;
                            }
                            int digit = value % 10;
                            int fact = 1;
                            for (int i = 2; i <= digit; ++i) {
                                fact *= i;
                            }
                            sum += fact;
                        }
                    }
                    dst[r * dst_stride + c] = sum;
                    checksum += (sum & 1023);
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_factorial_neighborhood_map(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    static const int fact_lut[10] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880};
    int checksum = 0;
    int fact_map[rows * src_stride];

    for (int r = 0; r < rows; ++r) {
        int src_row = r * src_stride;
        int dst_row = r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            int v = src[src_row + c];
            if (v < 0) {
                v = -v;
            }
            int fact = fact_lut[v % 10];
            fact_map[src_row + c] = fact;
            dst[dst_row + c] = fact;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vuint32m1_t vchk = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = fact_map + (r - 1) * src_stride;
        const int *row_0 = fact_map + r * src_stride;
        const int *row_p1 = fact_map + (r + 1) * src_stride;
        int *out_row = dst + r * dst_stride;

        const int c_end = cols - 1;
        int c = 1;
        while (c < c_end) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s = __riscv_vadd_vv_i32m1(s, a2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);
            s = __riscv_vadd_vv_i32m1(s, d0, vl);
            s = __riscv_vadd_vv_i32m1(s, d1, vl);
            s = __riscv_vadd_vv_i32m1(s, d2, vl);

            __riscv_vse32_v_i32m1(out_row + c, s, vl);

            vint32m1_t chk = __riscv_vand_vx_i32m1(s, 1023, vl);
            vchk = __riscv_vadd_vv_u32m1(vchk, __riscv_vreinterpret_v_i32m1_u32m1(chk), vl);

            c += (int)vl;
        }
    }

    const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vchk, vzero_u32, vlmax);
    checksum = (int)__riscv_vmv_x_s_u32m1_u32(red);

    return checksum;
}
