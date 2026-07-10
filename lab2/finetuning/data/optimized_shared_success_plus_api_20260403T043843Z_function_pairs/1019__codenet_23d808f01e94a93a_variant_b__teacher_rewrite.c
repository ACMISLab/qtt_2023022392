/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1019
 * Dataset record id: teacher::codenet_23d808f01e94a93a_variant_b::grounded_direct_v1
 * sample_id: codenet_23d808f01e94a93a_variant_b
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
int cross_neighborhood_gcd_pass(const int *src, int *dst, int rows, int cols, int stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int i = 0;
    int checksum = 0;

    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int idx = i * stride + j;
            int center = src[idx];
            if (center < 0) {
                center = -center;
            }

            if (i == 0 || j == 0 || i == rows - 1 || j == cols - 1) {
                dst[idx] = center;
                checksum += center;
                j++;
                continue;
            }

            int neighbors[4];
            neighbors[0] = src[(i - 1) * stride + j];
            neighbors[1] = src[(i + 1) * stride + j];
            neighbors[2] = src[i * stride + (j - 1)];
            neighbors[3] = src[i * stride + (j + 1)];

            int g = center;
            int k = 0;
            while (k < 4) {
                int b = neighbors[k];
                if (b < 0) {
                    b = -b;
                }

                int a = g;
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                g = a;
                k++;
            }

            dst[idx] = g;
            checksum += g;
            j++;
        }
        i++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cross_neighborhood_gcd_pass(const int *src, int *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    int checksum_scalar = 0;

    for (int i = 0; i < rows; ++i) {
        int row_base = i * stride;
        const int *row = src + row_base;
        const int *row_up = row - stride;
        const int *row_down = row + stride;

        if (i == 0 || i == rows - 1 || cols == 1) {
            for (int j = 0; j < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vl);
                vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, neg, vl);
                __riscv_vse32_v_i32m1(dst + row_base + j, vabs, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vabs, vl);
                j += (int)vl;
            }
            continue;
        }

        int center0 = row[0];
        if (center0 < 0) {
            center0 = -center0;
        }
        dst[row_base] = center0;
        checksum_scalar += center0;

        int centern = row[cols - 1];
        if (centern < 0) {
            centern = -centern;
        }
        dst[row_base + (cols - 1)] = centern;
        checksum_scalar += centern;

        for (int j = 1; j < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row + j, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + j, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + j, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(row + (j - 1), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(row + (j + 1), vl);

            vbool32_t neg;
            vint32m1_t vneg;

            neg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            vneg = __riscv_vsub_vv_i32m1(vzero, vcenter, vl);
            vcenter = __riscv_vmerge_vvm_i32m1(vcenter, vneg, neg, vl);

            neg = __riscv_vmslt_vx_i32m1_b32(vup, 0, vl);
            vneg = __riscv_vsub_vv_i32m1(vzero, vup, vl);
            vup = __riscv_vmerge_vvm_i32m1(vup, vneg, neg, vl);

            neg = __riscv_vmslt_vx_i32m1_b32(vdown, 0, vl);
            vneg = __riscv_vsub_vv_i32m1(vzero, vdown, vl);
            vdown = __riscv_vmerge_vvm_i32m1(vdown, vneg, neg, vl);

            neg = __riscv_vmslt_vx_i32m1_b32(vleft, 0, vl);
            vneg = __riscv_vsub_vv_i32m1(vzero, vleft, vl);
            vleft = __riscv_vmerge_vvm_i32m1(vleft, vneg, neg, vl);

            neg = __riscv_vmslt_vx_i32m1_b32(vright, 0, vl);
            vneg = __riscv_vsub_vv_i32m1(vzero, vright, vl);
            vright = __riscv_vmerge_vvm_i32m1(vright, vneg, neg, vl);

            vint32m1_t g = vcenter;
            vint32m1_t a;
            vint32m1_t b;
            vbool32_t mb;

            a = g;
            b = vup;
            mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                vint32m1_t t = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_i32m1(b, t, mb, vl);
                mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            g = a;

            a = g;
            b = vdown;
            mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                vint32m1_t t = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_i32m1(b, t, mb, vl);
                mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            g = a;

            a = g;
            b = vleft;
            mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                vint32m1_t t = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_i32m1(b, t, mb, vl);
                mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            g = a;

            a = g;
            b = vright;
            mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                vint32m1_t t = __riscv_vrem_vv_i32m1(a, b, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_i32m1(b, t, mb, vl);
                mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            g = a;

            __riscv_vse32_v_i32m1(dst + row_base + j, g, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, g, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return checksum_scalar + __riscv_vmv_x_s_i32m1_i32(vsum_red);
}
