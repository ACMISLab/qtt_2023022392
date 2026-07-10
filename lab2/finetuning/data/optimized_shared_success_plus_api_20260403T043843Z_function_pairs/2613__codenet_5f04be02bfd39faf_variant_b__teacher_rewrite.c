/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2613
 * Dataset record id: teacher::codenet_5f04be02bfd39faf_variant_b::grounded_direct_v1
 * sample_id: codenet_5f04be02bfd39faf_variant_b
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
void neighborhood_sieve_accumulate(int rows, int cols,
                                   const int input[rows][cols],
                                   int output[rows][cols],
                                   unsigned char keep[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            keep[r][c] = 1;
            output[r][c] = 0;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 1; i * i < limit; ++i) {
        if (keep[i][i]) {
            for (int j = 0; i * (j + 2) < limit; ++j) {
                int k = i * (j + 2);
                keep[k][k] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (keep[r][c]) {
                    output[r][c] = input[r][c];
                }
            }
        }
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            if (!keep[r][c]) {
                continue;
            }
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += input[r + dr][c + dc];
                }
            }
            output[r][c] = sum;
        }
    }

    for (int c = 0; c < cols; ++c) {
        if (keep[0][c]) {
            output[0][c] = input[0][c];
        }
        if (keep[rows - 1][c]) {
            output[rows - 1][c] = input[rows - 1][c];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        if (keep[r][0]) {
            output[r][0] = input[r][0];
        }
        if (keep[r][cols - 1]) {
            output[r][cols - 1] = input[r][cols - 1];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_sieve_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols],
                                   unsigned char keep[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const size_t vlmax4 = __riscv_vsetvl_e32m4((size_t)-1);
    const vuint8m8_t vone8 = __riscv_vmv_v_x_u8m8(1, __riscv_vsetvl_e8m8((size_t)-1));
    const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax4);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(cols - c));
            __riscv_vse8_v_u8m8(&keep[r][c], vone8, vl);
            c += (int)vl;
        }
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            __riscv_vse32_v_i32m4(&output[r][c], vzero32, vl);
            c += (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 1; i * i < limit; ++i) {
        if (keep[i][i]) {
            for (int j = 0; i * (j + 2) < limit; ++j) {
                int k = i * (j + 2);
                keep[k][k] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vuint8m1_t km = __riscv_vle8_v_u8m1(&keep[r][c], vl);
                vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(km, 0, vl);
                vint32m4_t vin = __riscv_vle32_v_i32m4(&input[r][c], vl);
                vint32m4_t vout =
                    __riscv_vmerge_vxm_i32m4(vin, 0, __riscv_vmnot_m_b8(m_keep, vl), vl);
                __riscv_vse32_v_i32m4(&output[r][c], vout, vl);
                c += (int)vl;
            }
        }
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *rowm1 = input[r - 1];
        const int *row0 = input[r];
        const int *rowp1 = input[r + 1];
        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - 1 - c));

            vuint8m1_t km = __riscv_vle8_v_u8m1(&keep[r][c], vl);
            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(km, 0, vl);

            vint32m4_t vsum = __riscv_vle32_v_i32m4(rowm1 + (c - 1), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(rowm1 + c, vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(rowm1 + (c + 1), vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(row0 + (c - 1), vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(row0 + c, vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(row0 + (c + 1), vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(rowp1 + (c - 1), vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(rowp1 + c, vl), vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, __riscv_vle32_v_i32m4(rowp1 + (c + 1), vl), vl);

            vint32m4_t vout =
                __riscv_vmerge_vxm_i32m4(vsum, 0, __riscv_vmnot_m_b8(m_keep, vl), vl);
            __riscv_vse32_v_i32m4(&output[r][c], vout, vl);
            c += (int)vl;
        }
    }

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
        vuint8m1_t kt = __riscv_vle8_v_u8m1(&keep[0][c], vl);
        vbool8_t mt = __riscv_vmsne_vx_u8m1_b8(kt, 0, vl);
        vint32m4_t vt = __riscv_vle32_v_i32m4(&input[0][c], vl);
        vt = __riscv_vmerge_vxm_i32m4(vt, 0, __riscv_vmnot_m_b8(mt, vl), vl);
        __riscv_vse32_v_i32m4(&output[0][c], vt, vl);

        vuint8m1_t kb = __riscv_vle8_v_u8m1(&keep[rows - 1][c], vl);
        vbool8_t mb = __riscv_vmsne_vx_u8m1_b8(kb, 0, vl);
        vint32m4_t vb = __riscv_vle32_v_i32m4(&input[rows - 1][c], vl);
        vb = __riscv_vmerge_vxm_i32m4(vb, 0, __riscv_vmnot_m_b8(mb, vl), vl);
        __riscv_vse32_v_i32m4(&output[rows - 1][c], vb, vl);

        c += (int)vl;
    }

    for (int r = 1; r < rows - 1; ++r) {
        if (keep[r][0]) {
            output[r][0] = input[r][0];
        }
        if (keep[r][cols - 1]) {
            output[r][cols - 1] = input[r][cols - 1];
        }
    }
}
