/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2836
 * Dataset record id: teacher::codenet_6825ed151fd04ff9_variant_b::grounded_direct_v1
 * sample_id: codenet_6825ed151fd04ff9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int neighbor_block_gcd_map(const int *matrix, int rows, int cols, int *out) {
    int total = 0;
    int r = 0;

    if (!matrix || !out || rows < 2 || cols < 2) {
        return 0;
    }

    while (r < rows - 1) {
        int c = 0;
        while (c < cols - 1) {
            int block[4];
            int g;
            int i = 1;

            block[0] = matrix[r * cols + c];
            block[1] = matrix[r * cols + (c + 1)];
            block[2] = matrix[(r + 1) * cols + c];
            block[3] = matrix[(r + 1) * cols + (c + 1)];

            if (block[0] < 0) block[0] = -block[0];
            if (block[1] < 0) block[1] = -block[1];
            if (block[2] < 0) block[2] = -block[2];
            if (block[3] < 0) block[3] = -block[3];

            g = block[0];
            while (i < 4) {
                int x = g;
                int y = block[i];
                while (y > 0) {
                    int tmp = x % y;
                    x = y;
                    y = tmp;
                }
                g = x;
                i++;
            }

            out[r * cols + c] = g;
            total += g;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighbor_block_gcd_map(const int *matrix, int rows, int cols, int *out)
{
    if (!matrix || !out || rows < 2 || cols < 2) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 1));
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        int row0 = r * cols;
        int row1 = row0 + cols;
        int c = 0;

        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(matrix + row0 + c, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(matrix + row0 + c + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(matrix + row1 + c, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(matrix + row1 + c + 1, vl);

            v00 = __riscv_vmax_vv_i32m1(v00, __riscv_vneg_v_i32m1(v00, vl), vl);
            v01 = __riscv_vmax_vv_i32m1(v01, __riscv_vneg_v_i32m1(v01, vl), vl);
            v10 = __riscv_vmax_vv_i32m1(v10, __riscv_vneg_v_i32m1(v10, vl), vl);
            v11 = __riscv_vmax_vv_i32m1(v11, __riscv_vneg_v_i32m1(v11, vl), vl);

            vint32m1_t a = v00;
            vint32m1_t b = v01;
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_i32m1(b, rem, m, vl);
                m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            vint32m1_t g = a;

            a = g;
            b = v10;
            m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_i32m1(b, rem, m, vl);
                m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            g = a;

            a = g;
            b = v11;
            m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_i32m1(b, rem, m, vl);
                m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            g = a;

            __riscv_vse32_v_i32m1(out + row0 + c, g, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, g, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtot);
}
