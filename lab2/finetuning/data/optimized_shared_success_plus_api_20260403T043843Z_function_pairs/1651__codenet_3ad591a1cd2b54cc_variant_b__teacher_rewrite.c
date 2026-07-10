/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1651
 * Dataset record id: teacher::codenet_3ad591a1cd2b54cc_variant_b::grounded_direct_v1
 * sample_id: codenet_3ad591a1cd2b54cc_variant_b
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
int analyze_matrix_hits(int *a, const int *b, int rows, int cols, int stride, int *block_sum, int block_stride) {
    if (!a || !b || !block_sum || rows <= 0 || cols <= 0 || stride < cols || block_stride < (cols + 1) / 2) {
        return -1;
    }

    int hit = 0;
    int blow = 0;

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            int target = b[idx];

            if (a[idx] == target) {
                a[idx] = 0;
                hit++;
            } else {
                int near = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int rbase = rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((dr == 0 && dc == 0) || cc < 0 || cc >= cols) {
                            continue;
                        }
                        if (a[rbase + cc] == target) {
                            near = 1;
                            break;
                        }
                    }
                    if (near) {
                        break;
                    }
                }
                blow += near;
            }
        }
    }

    for (int br = 0, out_r = 0; br < rows; br += 2, ++out_r) {
        for (int bc = 0, out_c = 0; bc < cols; bc += 2, ++out_c) {
            int sum = 0;
            for (int r = br; r < br + 2 && r < rows; ++r) {
                int base = r * stride;
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    sum += a[base + c];
                }
            }
            block_sum[out_r * block_stride + out_c] = sum;
        }
    }

    return hit * 16 + blow;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_matrix_hits(int *a, const int *b, int rows, int cols, int stride, int *block_sum, int block_stride)
{
    if (!a || !b || !block_sum || rows <= 0 || cols <= 0 || stride < cols || block_stride < (cols + 1) / 2) {
        return -1;
    }

    int hit = 0;
    int blow = 0;

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            int target = b[idx];

            if (a[idx] == target) {
                a[idx] = 0;
                hit++;
            } else {
                int near = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int rbase = rr * stride;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((dr == 0 && dc == 0) || cc < 0 || cc >= cols) {
                            continue;
                        }
                        if (a[rbase + cc] == target) {
                            near = 1;
                            break;
                        }
                    }
                    if (near) {
                        break;
                    }
                }
                blow += near;
            }
        }
    }

    ptrdiff_t a_byte_stride2 = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

    for (int br = 0, out_r = 0; br < rows; br += 2, ++out_r) {
        int r0 = br;
        int r1 = br + 1;
        int out_base = out_r * block_stride;

        int bc = 0;
        int out_c = 0;

        int even_cols = cols & ~1;
        while (bc < even_cols) {
            int blocks_remaining = (even_cols - bc) / 2;
            size_t avl = (size_t)blocks_remaining;
            if (avl > (size_t)256) {
                avl = (size_t)256;
            }
            size_t vl = __riscv_vsetvl_e32m1(avl);

            const int *row0 = a + r0 * stride + bc;
            vint32m1_t r0c0 = __riscv_vlse32_v_i32m1((const int32_t *)row0, a_byte_stride2, vl);
            vint32m1_t r0c1 = __riscv_vlse32_v_i32m1((const int32_t *)(row0 + 1), a_byte_stride2, vl);
            vint32m1_t total = __riscv_vadd_vv_i32m1(r0c0, r0c1, vl);

            if (r1 < rows) {
                const int *row1 = a + r1 * stride + bc;
                vint32m1_t r1c0 = __riscv_vlse32_v_i32m1((const int32_t *)row1, a_byte_stride2, vl);
                vint32m1_t r1c1 = __riscv_vlse32_v_i32m1((const int32_t *)(row1 + 1), a_byte_stride2, vl);
                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(r1c0, r1c1, vl);
                total = __riscv_vadd_vv_i32m1(total, sum1, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(block_sum + out_base + out_c), total, vl);

            bc += (int)(vl * 2);
            out_c += (int)vl;
        }

        if (bc < cols) {
            int sum = a[r0 * stride + bc];
            if (r1 < rows) {
                sum += a[r1 * stride + bc];
            }
            block_sum[out_base + out_c] = sum;
        }
    }

    return hit * 16 + blow;
}
