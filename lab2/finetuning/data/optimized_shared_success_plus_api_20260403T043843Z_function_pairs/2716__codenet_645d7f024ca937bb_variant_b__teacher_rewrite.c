/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2716
 * Dataset record id: teacher::codenet_645d7f024ca937bb_variant_b::grounded_direct_v1
 * sample_id: codenet_645d7f024ca937bb_variant_b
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
void sieve_weighted_stencil(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = (input[r][c] != 0) ? 1 : 0;
        }
    }

    if (total > 0) {
        output[0][0] = 0;
    }
    if (total > 1) {
        int r1 = 1 / cols;
        int c1 = 1 % cols;
        output[r1][c1] = 0;
    }

    for (int factor = 2; factor < total; ++factor) {
        int fr = factor / cols;
        int fc = factor % cols;
        if (output[fr][fc]) {
            for (int multiple = factor + factor; multiple < total; multiple += factor) {
                int mr = multiple / cols;
                int mc = multiple % cols;
                output[mr][mc] = 0;
            }
        }
    }

    int mask[rows][cols];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = output[r][c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += input[rr][cc] * mask[rr][cc];
                }
            }
            output[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_weighted_stencil(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    const int *in_flat = (const int *)&input[0][0];
    int *out_flat = (int *)&output[0][0];

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)in_flat + i, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vin, 0, vl);
        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vadd_vx_i32m1_m(m_nz, vout, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)out_flat + i, vout, vl);
        i += (int)vl;
    }

    if (total > 0) {
        out_flat[0] = 0;
    }
    if (total > 1) {
        out_flat[1] = 0;
    }

    for (int factor = 2; factor < total; ++factor) {
        if (out_flat[factor]) {
            int multiple = factor + factor;
            if (multiple >= total) {
                continue;
            }
            ptrdiff_t byte_stride = (ptrdiff_t)factor * (ptrdiff_t)sizeof(int32_t);
            while (multiple < total) {
                size_t remaining = (size_t)((total - multiple + factor - 1) / factor);
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(out_flat + multiple), byte_stride, vzero, vl);
                multiple += (int)(vl * (size_t)factor);
            }
        }
    }

    int mask[rows][cols];
    int *mask_flat = (int *)&mask[0][0];

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)out_flat + i, vl);
        __riscv_vse32_v_i32m1((int32_t *)mask_flat + i, v, vl);
        i += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out_flat + r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int *in_r = in_flat + rr * cols;
                const int *m_r = mask_flat + rr * cols;
                sum += in_r[0] * m_r[0];
            }
            out_row[0] = sum;
            continue;
        }

        {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int *in_r = in_flat + rr * cols;
                const int *m_r = mask_flat + rr * cols;
                sum += in_r[0] * m_r[0];
                sum += in_r[1] * m_r[1];
            }
            out_row[0] = sum;
        }

        {
            int sum = 0;
            int c_last = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                const int *in_r = in_flat + rr * cols;
                const int *m_r = mask_flat + rr * cols;
                sum += in_r[c_last - 1] * m_r[c_last - 1];
                sum += in_r[c_last] * m_r[c_last];
            }
            out_row[c_last] = sum;
        }

        if (cols <= 2) {
            continue;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }

                const int *in_r = in_flat + rr * cols;
                const int *m_r = mask_flat + rr * cols;

                vint32m1_t in_l = __riscv_vle32_v_i32m1((const int32_t *)(in_r + c - 1), vl);
                vint32m1_t m_l = __riscv_vle32_v_i32m1((const int32_t *)(m_r + c - 1), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(in_l, m_l, vl), vl);

                vint32m1_t in_c = __riscv_vle32_v_i32m1((const int32_t *)(in_r + c), vl);
                vint32m1_t m_c = __riscv_vle32_v_i32m1((const int32_t *)(m_r + c), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(in_c, m_c, vl), vl);

                vint32m1_t in_rv = __riscv_vle32_v_i32m1((const int32_t *)(in_r + c + 1), vl);
                vint32m1_t m_rv = __riscv_vle32_v_i32m1((const int32_t *)(m_r + c + 1), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(in_rv, m_rv, vl), vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);
            c += (int)vl;
        }
    }
}
