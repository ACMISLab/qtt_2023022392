/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2806
 * Dataset record id: teacher::codenet_673abc4dd18a2a4a_variant_b::grounded_direct_v1
 * sample_id: codenet_673abc4dd18a2a4a_variant_b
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
int neighborhood_gcd_filter(const int *in, int rows, int cols, int stride, int *out) {
    if (!in || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            out[i * stride + j] = 0;
            j++;
        }
        i++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int produced = 0;
    i = 1;
    while (i < rows - 1) {
        int j = 1;
        while (j < cols - 1) {
            int idx = i * stride + j;
            int center = in[idx];
            int neighbors = in[idx - 1] + in[idx + 1] + in[idx - stride] + in[idx + stride];

            int a = center < 0 ? -center : center;
            int b = neighbors < 0 ? -neighbors : neighbors;

            if (a != 0 && b != 0) {
                while (a != b) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                out[idx] = a;
            }

            produced++;
            j++;
        }
        i++;
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_filter(const int *in, int rows, int cols, int stride, int *out)
{
    if (!in || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + i * stride + j, vz, vl);
            j += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int produced = 0;
    for (int i = 1; i < rows - 1; ++i) {
        const int *row = in + (size_t)i * (size_t)stride;
        const int *row_up = row - stride;
        const int *row_down = row + stride;
        int *out_row = out + (size_t)i * (size_t)stride;
        int j = 1;
        while (j < cols - 1) {
            int remain = (cols - 1) - j;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
            const int *p = row + j;

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(p, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(p - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(p + 1, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + j, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + j, vl);

            vint32m1_t vs1 = __riscv_vadd_vv_i32m1(vleft, vright, vl);
            vint32m1_t vs2 = __riscv_vadd_vv_i32m1(vup, vdown, vl);
            vint32m1_t vneighbors = __riscv_vadd_vv_i32m1(vs1, vs2, vl);

            vbool32_t mneg_c = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            vint32m1_t vneg_c = __riscv_vneg_v_i32m1(vcenter, vl);
            vint32m1_t va = __riscv_vmerge_vvm_i32m1(vcenter, vneg_c, mneg_c, vl);

            vbool32_t mneg_n = __riscv_vmslt_vx_i32m1_b32(vneighbors, 0, vl);
            vint32m1_t vneg_n = __riscv_vneg_v_i32m1(vneighbors, vl);
            vint32m1_t vb = __riscv_vmerge_vvm_i32m1(vneighbors, vneg_n, mneg_n, vl);

            vbool32_t mnz_a = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
            vbool32_t mnz_b = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            vbool32_t m_active = __riscv_vmand_mm_b32(mnz_a, mnz_b, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            va = __riscv_vmerge_vvm_i32m1(vzero, va, m_active, vl);
            vb = __riscv_vmerge_vvm_i32m1(vzero, vb, m_active, vl);

            vint32m1_t a = va;
            vint32m1_t b = vb;
            for (;;) {
                vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                if (__riscv_vcpop_m_b32(mb, vl) == 0) {
                    break;
                }
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(vone, b, mb, vl);
                vint32m1_t r = __riscv_vrem_vv_i32m1(a, b_safe, vl);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_i32m1(b, r, mb, vl);
            }

            __riscv_vse32_v_i32m1(out_row + j, a, vl);
            produced += (int)vl;
            j += (int)vl;
        }
    }

    return produced;
}
