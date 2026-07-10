/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2480
 * Dataset record id: teacher::codenet_59cc55bd7e098fca_variant_b::grounded_direct_v1
 * sample_id: codenet_59cc55bd7e098fca_variant_b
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
void block_neighborhood_mix(const int *src, int *dst, int rows, int cols, int stride, int key) {
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int digits[5];
    unsigned int recx = (key < 0) ? (unsigned int)(0u - (unsigned int)key) : (unsigned int)key;

    for (int i = 4; i > 0; --i) {
        digits[i] = (int)(recx % 10u);
        recx /= 10u;
    }
    digits[0] = (int)(recx % 10u);

    for (int r = 0; r < rows; ++r) {
        dst[r * stride] = src[r * stride];
        if (cols > 1) {
            dst[r * stride + (cols - 1)] = src[r * stride + (cols - 1)];
        }
    }
    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        if (rows > 1) {
            dst[(rows - 1) * stride + c] = src[(rows - 1) * stride + c];
        }
    }

    for (int rb = 1; rb < rows - 1; rb += 2) {
        for (int cb = 1; cb < cols - 1; cb += 2) {
            int block_tag = ((rb >> 1) + (cb >> 1)) % 5;

            for (int r = rb; r < rb + 2 && r < rows - 1; ++r) {
                for (int c = cb; c < cb + 2 && c < cols - 1; ++c) {
                    int acc = 0;
                    int idx = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int base = (r + dr) * stride + (c - 1);
                        for (int dc = 0; dc < 3; ++dc) {
                            int w = digits[(block_tag + idx) % 5] + 1;
                            acc += src[base + dc] * w;
                            ++idx;
                        }
                    }

                    dst[r * stride + c] = acc / 9;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_mix(const int *src, int *dst, int rows, int cols, int stride, int key)
{
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int digits[5];
    unsigned int recx = (key < 0) ? (unsigned int)(0u - (unsigned int)key) : (unsigned int)key;

    for (int i = 4; i > 0; --i) {
        digits[i] = (int)(recx % 10u);
        recx /= 10u;
    }
    digits[0] = (int)(recx % 10u);

    for (int r = 0; r < rows; ++r) {
        dst[r * stride] = src[r * stride];
        if (cols > 1) {
            dst[r * stride + (cols - 1)] = src[r * stride + (cols - 1)];
        }
    }
    for (int c = 0; c < cols; ++c) {
        dst[c] = src[c];
        if (rows > 1) {
            dst[(rows - 1) * stride + c] = src[(rows - 1) * stride + c];
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    int tile_rows = (rows - 1) / 2;
    int tile_cols = (cols - 1) / 2;
    int tc_limit_dc0 = tile_cols;
    int tc_limit_dc1 = tile_cols - ((cols & 1) ? 1 : 0);
    ptrdiff_t byte_stride10 = (ptrdiff_t)10 * (ptrdiff_t)sizeof(int);

    for (int tr = 0; tr < tile_rows; ++tr) {
        int rb = 1 + 2 * tr;
        for (int dr = 0; dr < 2; ++dr) {
            int r = rb + dr;
            if (r >= rows - 1) {
                continue;
            }

            for (int dc_in = 0; dc_in < 2; ++dc_in) {
                int tc_limit = (dc_in == 0) ? tc_limit_dc0 : tc_limit_dc1;
                if (tc_limit <= 0) {
                    continue;
                }

                for (int rem = 0; rem < 5; ++rem) {
                    int first_tc = rem;
                    if (first_tc >= tc_limit) {
                        continue;
                    }

                    int block_tag = (tr + rem) % 5;
                    int w[9];
                    for (int idx = 0; idx < 9; ++idx) {
                        w[idx] = digits[(block_tag + idx) % 5] + 1;
                    }

                    int group_count = ((tc_limit - first_tc - 1) / 5) + 1;
                    int done = 0;

                    while (done < group_count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(group_count - done));
                        int tc_base = first_tc + done * 5;
                        int c_base = 1 + 2 * tc_base + dc_in;

                        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                        int widx = 0;

                        for (int ndr = -1; ndr <= 1; ++ndr) {
                            const int *row_ptr = src + (r + ndr) * stride + (c_base - 1);

                            vint32m1_t v0 = __riscv_vlse32_v_i32m1(row_ptr + 0, byte_stride10, vl);
                            vint32m1_t v1 = __riscv_vlse32_v_i32m1(row_ptr + 1, byte_stride10, vl);
                            vint32m1_t v2 = __riscv_vlse32_v_i32m1(row_ptr + 2, byte_stride10, vl);

                            vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vmul_vx_i32m1(v0, w[widx++], vl), vl);
                            vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vmul_vx_i32m1(v1, w[widx++], vl), vl);
                            vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vmul_vx_i32m1(v2, w[widx++], vl), vl);
                        }

                        vint32m1_t vout = __riscv_vdiv_vx_i32m1(vacc, 9, vl);
                        __riscv_vsse32_v_i32m1(dst + r * stride + c_base, byte_stride10, vout, vl);

                        done += (int)vl;
                    }
                }
            }
        }
    }
}
