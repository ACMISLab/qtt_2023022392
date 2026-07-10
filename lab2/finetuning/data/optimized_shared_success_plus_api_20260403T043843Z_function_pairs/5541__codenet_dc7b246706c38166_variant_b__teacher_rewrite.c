/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5541
 * Dataset record id: teacher::codenet_dc7b246706c38166_variant_b::grounded_direct_v1
 * sample_id: codenet_dc7b246706c38166_variant_b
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
int sieve_guided_block_stencil(const int *src, int *dst, unsigned char *active_row, int rows, int cols, int stride)
{
    int kept = 0;
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = 0;
        }
    }

    for (int i = 2; i < rows - 1; ++i) {
        if (!active_row[i]) {
            continue;
        }

        ++kept;
        for (int j = i + i; j < rows - 1; j += i) {
            active_row[j] = 0;
        }

        int c = 1;
        for (; c + 3 < cols - 1; c += 4) {
            for (int k = 0; k < 4; ++k) {
                int cc = c + k;
                int sum =
                    src[(i - 1) * stride + (cc - 1)] + src[(i - 1) * stride + cc] + src[(i - 1) * stride + (cc + 1)] +
                    src[i * stride + (cc - 1)] + src[i * stride + cc] + src[i * stride + (cc + 1)] +
                    src[(i + 1) * stride + (cc - 1)] + src[(i + 1) * stride + cc] + src[(i + 1) * stride + (cc + 1)];

                dst[i * stride + cc] += sum;

                for (int rr = i + i; rr < rows - 1; rr += i) {
                    dst[rr * stride + cc] += sum / 4;
                }
            }
        }

        for (; c < cols - 1; ++c) {
            int sum =
                src[(i - 1) * stride + (c - 1)] + src[(i - 1) * stride + c] + src[(i - 1) * stride + (c + 1)] +
                src[i * stride + (c - 1)] + src[i * stride + c] + src[i * stride + (c + 1)] +
                src[(i + 1) * stride + (c - 1)] + src[(i + 1) * stride + c] + src[(i + 1) * stride + (c + 1)];

            dst[i * stride + c] += sum;

            for (int rr = i + i; rr < rows - 1; rr += i) {
                dst[rr * stride + c] += sum / 4;
            }
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_guided_block_stencil(const int *src, int *dst, unsigned char *active_row, int rows, int cols, int stride)
{
    int kept = 0;
    if (rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + r * stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(drow + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int i = 2; i < rows - 1; ++i) {
        if (!active_row[i]) {
            continue;
        }

        ++kept;
        for (int j = i + i; j < rows - 1; j += i) {
            active_row[j] = 0;
        }

        const int *row_m1 = src + (i - 1) * stride;
        const int *row_0 = src + i * stride;
        const int *row_p1 = src + (i + 1) * stride;
        int *dst_i = dst + i * stride;

        int c = 1;
        const int c_end = cols - 1;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d2, vl);

            vint32m1_t cur_i = __riscv_vle32_v_i32m1(dst_i + c, vl);
            cur_i = __riscv_vadd_vv_i32m1(cur_i, sum, vl);
            __riscv_vse32_v_i32m1(dst_i + c, cur_i, vl);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(sum, 31, vl);
            vint32m1_t vbias = __riscv_vand_vx_i32m1(vsign, 3, vl);
            vint32m1_t vsumb = __riscv_vadd_vv_i32m1(sum, vbias, vl);
            vint32m1_t quarter = __riscv_vsra_vx_i32m1(vsumb, 2, vl);

            for (int rr = i + i; rr < rows - 1; rr += i) {
                int *dst_rr = dst + rr * stride;
                vint32m1_t cur_rr = __riscv_vle32_v_i32m1(dst_rr + c, vl);
                cur_rr = __riscv_vadd_vv_i32m1(cur_rr, quarter, vl);
                __riscv_vse32_v_i32m1(dst_rr + c, cur_rr, vl);
            }

            c += (int)vl;
        }
    }

    return kept;
}
