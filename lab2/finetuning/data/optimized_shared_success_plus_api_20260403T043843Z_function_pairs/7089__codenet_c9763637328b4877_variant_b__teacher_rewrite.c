/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7089
 * Dataset record id: teacher::codenet_c9763637328b4877_variant_b::grounded_direct_v1
 * sample_id: codenet_c9763637328b4877_variant_b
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
void accumulate_odd_neighborhood(const int *grid, int *out, int rows, int cols, int stride) {
    for (int r = 0; r < rows; ++r) {
        const int *src_row = grid + r * stride;
        int *dst_row = out + r * stride;
        for (int c = 0; c < cols; ++c) {
            dst_row[c] = src_row[c];
        }
    }

    for (int r = 1; r < rows - 1; r += 2) {
        for (int c = 1; c < cols - 1; c += 2) {
            int sum3x3 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *p = grid + (r + dr) * stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum3x3 += p[dc];
                }
            }

            int center = grid[r * stride + c];
            int cross = grid[r * stride + (c - 1)] + grid[r * stride + (c + 1)]
                      + grid[(r - 1) * stride + c] + grid[(r + 1) * stride + c];

            out[r * stride + c] = (sum3x3 + cross - center) / 4;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_odd_neighborhood(const int *grid, int *out, int rows, int cols, int stride)
{
    for (int r = 0; r < rows; ++r) {
        const int *src_row = grid + r * stride;
        int *dst_row = out + r * stride;
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src_row + c, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    ptrdiff_t byte_stride_odd = (ptrdiff_t)(2 * (int)sizeof(int));
    int odd_count = (cols - 1) / 2;

    for (int r = 1; r < rows - 1; r += 2) {
        const int *row_up = grid + (r - 1) * stride;
        const int *row_mid = grid + r * stride;
        const int *row_dn = grid + (r + 1) * stride;
        int *dst_row = out + r * stride;

        for (int i = 0; i < odd_count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(odd_count - i));
            int base = i * 2;

            vint32m1_t ul = __riscv_vlse32_v_i32m1(row_up + base, byte_stride_odd, vl);
            vint32m1_t um = __riscv_vlse32_v_i32m1(row_up + base + 1, byte_stride_odd, vl);
            vint32m1_t ur = __riscv_vlse32_v_i32m1(row_up + base + 2, byte_stride_odd, vl);

            vint32m1_t ml = __riscv_vlse32_v_i32m1(row_mid + base, byte_stride_odd, vl);
            vint32m1_t mr = __riscv_vlse32_v_i32m1(row_mid + base + 2, byte_stride_odd, vl);

            vint32m1_t dl = __riscv_vlse32_v_i32m1(row_dn + base, byte_stride_odd, vl);
            vint32m1_t dm = __riscv_vlse32_v_i32m1(row_dn + base + 1, byte_stride_odd, vl);
            vint32m1_t dr = __riscv_vlse32_v_i32m1(row_dn + base + 2, byte_stride_odd, vl);

            vint32m1_t cross = __riscv_vadd_vv_i32m1(ml, mr, vl);
            cross = __riscv_vadd_vv_i32m1(cross, um, vl);
            cross = __riscv_vadd_vv_i32m1(cross, dm, vl);
            vint32m1_t cross2 = __riscv_vadd_vv_i32m1(cross, cross, vl);

            vint32m1_t diag = __riscv_vadd_vv_i32m1(ul, ur, vl);
            diag = __riscv_vadd_vv_i32m1(diag, dl, vl);
            diag = __riscv_vadd_vv_i32m1(diag, dr, vl);

            vint32m1_t total = __riscv_vadd_vv_i32m1(cross2, diag, vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(total, 31, vl);
            vint32m1_t bias = __riscv_vand_vx_i32m1(sign, 3, vl);
            vint32m1_t adj = __riscv_vadd_vv_i32m1(total, bias, vl);
            vint32m1_t vout = __riscv_vsra_vx_i32m1(adj, 2, vl);
            __riscv_vsse32_v_i32m1(dst_row + base + 1, byte_stride_odd, vout, vl);

            i += (int)vl;
        }
    }
}
