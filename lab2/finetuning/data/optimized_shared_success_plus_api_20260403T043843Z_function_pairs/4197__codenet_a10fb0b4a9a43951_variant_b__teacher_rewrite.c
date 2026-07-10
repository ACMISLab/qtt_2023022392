/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4197
 * Dataset record id: teacher::codenet_a10fb0b4a9a43951_variant_b::grounded_direct_v1
 * sample_id: codenet_a10fb0b4a9a43951_variant_b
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
int neighborhood_gcd_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    int i = 0;
    int checksum = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    while (i < rows) {
        int j = 0;
        while (j < cols) {
            output[i][j] = 0;
            j++;
        }
        i++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    i = 1;
    while (i < rows - 1) {
        int j = 1;
        while (j < cols - 1) {
            int vertical = input[i - 1][j] + input[i + 1][j];
            int horizontal = input[i][j - 1] + input[i][j + 1];
            int a = (vertical < 0) ? -vertical : vertical;
            int b = (horizontal < 0) ? -horizontal : horizontal;
            int g;

            if (a == 0) {
                g = b;
            } else if (b == 0) {
                g = a;
            } else {
                while (a != b) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                g = a;
            }

            output[i][j] = g;
            checksum += g;
            j++;
        }
        i++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    int i = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    while (i < rows) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&output[i][j], vz, vl);
            j += (int)vl;
        }
        i++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_acc);

    i = 1;
    while (i < rows - 1) {
        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t vtop = __riscv_vle32_v_i32m1(&input[i - 1][j], vl);
            vint32m1_t vbottom = __riscv_vle32_v_i32m1(&input[i + 1][j], vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(&input[i][j - 1], vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(&input[i][j + 1], vl);

            vint32m1_t vvertical = __riscv_vadd_vv_i32m1(vtop, vbottom, vl);
            vint32m1_t vhorizontal = __riscv_vadd_vv_i32m1(vleft, vright, vl);

            vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vvertical, 0, vl);
            vint32m1_t vvertical_neg = __riscv_vmul_vx_i32m1(vvertical, -1, vl);
            vint32m1_t va = __riscv_vmerge_vvm_i32m1(vvertical, vvertical_neg, vneg, vl);

            vbool32_t hneg = __riscv_vmslt_vx_i32m1_b32(vhorizontal, 0, vl);
            vint32m1_t vhorizontal_neg = __riscv_vmul_vx_i32m1(vhorizontal, -1, vl);
            vint32m1_t vb = __riscv_vmerge_vvm_i32m1(vhorizontal, vhorizontal_neg, hneg, vl);

            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            while (__riscv_vcpop_m_b32(m, vl)) {
                vint32m1_t t = __riscv_vrem_vv_i32m1(va, vb, vl);
                va = __riscv_vmerge_vvm_i32m1(va, vb, m, vl);
                vb = __riscv_vmerge_vvm_i32m1(vb, t, m, vl);
                m = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            }

            __riscv_vse32_v_i32m1(&output[i][j], va, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, va, vl);

            j += (int)vl;
        }
        i++;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl_acc);
    int32_t red_buf[1];
    __riscv_vse32_v_i32m1(red_buf, vred, 1);

    return (int)red_buf[0];
}
