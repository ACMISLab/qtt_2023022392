/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1617
 * Dataset record id: teacher::codenet_3983e77f7a2bbb78_variant_b::grounded_direct_v1
 * sample_id: codenet_3983e77f7a2bbb78_variant_b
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
long long matrix_cross_gcd_accumulate(const long long *src, long long *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    long long total = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long value = 0;
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                long long center = src[r * stride + c];
                int n = 0;
                while (n < 4) {
                    int nr = r;
                    int nc = c;
                    if (n == 0) {
                        nr = r - 1;
                    } else if (n == 1) {
                        nr = r + 1;
                    } else if (n == 2) {
                        nc = c - 1;
                    } else {
                        nc = c + 1;
                    }

                    long long x = center >= 0 ? center : -center;
                    long long y = center - src[nr * stride + nc];
                    if (y < 0) {
                        y = -y;
                    }

                    while (y != 0) {
                        long long tem = y;
                        y = x % y;
                        x = tem;
                    }
                    value += x;
                    n++;
                }
            }
            dst[r * stride + c] = value;
            total += value;
            c++;
        }
        r++;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_cross_gcd_accumulate(const long long *src, long long *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            long long *dst_row = dst + (r * stride);
            int c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)(cols - c));
                vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);
                __riscv_vse64_v_u64m1((unsigned long long *)(dst_row + c), vzero, vl);
                c += (int)vl;
            }
        }
        return 0;
    }

    unsigned long vlmax = __riscv_vsetvl_e64m1((unsigned long)(cols - 2));
    vuint64m1_t vsum = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        long long *dst_row = dst + (r * stride);

        if (r == 0 || r == rows - 1) {
            int c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)(cols - c));
                vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);
                __riscv_vse64_v_u64m1((unsigned long long *)(dst_row + c), vzero, vl);
                c += (int)vl;
            }
            continue;
        }

        dst_row[0] = 0;
        dst_row[cols - 1] = 0;

        const long long *src_row = src + (r * stride);
        const long long *src_up = src + ((r - 1) * stride);
        const long long *src_dn = src + ((r + 1) * stride);

        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)((cols - 1) - c));
            vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);

            vuint64m1_t vcenter = __riscv_vle64_v_u64m1((const unsigned long long *)(src_row + c), vl);
            vuint64m1_t vup = __riscv_vle64_v_u64m1((const unsigned long long *)(src_up + c), vl);
            vuint64m1_t vdn = __riscv_vle64_v_u64m1((const unsigned long long *)(src_dn + c), vl);
            vuint64m1_t vleft = __riscv_vle64_v_u64m1((const unsigned long long *)(src_row + (c - 1)), vl);
            vuint64m1_t vright = __riscv_vle64_v_u64m1((const unsigned long long *)(src_row + (c + 1)), vl);

            vuint64m1_t sign = __riscv_vsrl_vx_u64m1(vcenter, 63, vl);
            vuint64m1_t negmask = __riscv_vsub_vv_u64m1(vzero, sign, vl);
            vuint64m1_t cxor = __riscv_vxor_vv_u64m1(vcenter, negmask, vl);
            vuint64m1_t abs_center = __riscv_vsub_vv_u64m1(cxor, negmask, vl);

            vuint64m1_t diff_up = __riscv_vsub_vv_u64m1(vcenter, vup, vl);
            sign = __riscv_vsrl_vx_u64m1(diff_up, 63, vl);
            negmask = __riscv_vsub_vv_u64m1(vzero, sign, vl);
            vuint64m1_t dxor_up = __riscv_vxor_vv_u64m1(diff_up, negmask, vl);
            vuint64m1_t abs_up = __riscv_vsub_vv_u64m1(dxor_up, negmask, vl);

            vuint64m1_t diff_dn = __riscv_vsub_vv_u64m1(vcenter, vdn, vl);
            sign = __riscv_vsrl_vx_u64m1(diff_dn, 63, vl);
            negmask = __riscv_vsub_vv_u64m1(vzero, sign, vl);
            vuint64m1_t dxor_dn = __riscv_vxor_vv_u64m1(diff_dn, negmask, vl);
            vuint64m1_t abs_dn = __riscv_vsub_vv_u64m1(dxor_dn, negmask, vl);

            vuint64m1_t diff_lt = __riscv_vsub_vv_u64m1(vcenter, vleft, vl);
            sign = __riscv_vsrl_vx_u64m1(diff_lt, 63, vl);
            negmask = __riscv_vsub_vv_u64m1(vzero, sign, vl);
            vuint64m1_t dxor_lt = __riscv_vxor_vv_u64m1(diff_lt, negmask, vl);
            vuint64m1_t abs_lt = __riscv_vsub_vv_u64m1(dxor_lt, negmask, vl);

            vuint64m1_t diff_rt = __riscv_vsub_vv_u64m1(vcenter, vright, vl);
            sign = __riscv_vsrl_vx_u64m1(diff_rt, 63, vl);
            negmask = __riscv_vsub_vv_u64m1(vzero, sign, vl);
            vuint64m1_t dxor_rt = __riscv_vxor_vv_u64m1(diff_rt, negmask, vl);
            vuint64m1_t abs_rt = __riscv_vsub_vv_u64m1(dxor_rt, negmask, vl);

            vuint64m1_t a = abs_center;
            vuint64m1_t b = abs_up;
            while (1) {
                vbool64_t mb = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                long first = __riscv_vfirst_m_b64(mb, vl);
                if (first < 0) break;
                vuint64m1_t rrem = __riscv_vremu_vv_u64m1_m(mb, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_u64m1(b, rrem, mb, vl);
            }
            vuint64m1_t gcd_up = a;

            a = abs_center;
            b = abs_dn;
            while (1) {
                vbool64_t mb = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                long first = __riscv_vfirst_m_b64(mb, vl);
                if (first < 0) break;
                vuint64m1_t rrem = __riscv_vremu_vv_u64m1_m(mb, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_u64m1(b, rrem, mb, vl);
            }
            vuint64m1_t gcd_dn = a;

            a = abs_center;
            b = abs_lt;
            while (1) {
                vbool64_t mb = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                long first = __riscv_vfirst_m_b64(mb, vl);
                if (first < 0) break;
                vuint64m1_t rrem = __riscv_vremu_vv_u64m1_m(mb, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_u64m1(b, rrem, mb, vl);
            }
            vuint64m1_t gcd_lt = a;

            a = abs_center;
            b = abs_rt;
            while (1) {
                vbool64_t mb = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                long first = __riscv_vfirst_m_b64(mb, vl);
                if (first < 0) break;
                vuint64m1_t rrem = __riscv_vremu_vv_u64m1_m(mb, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_u64m1(b, rrem, mb, vl);
            }
            vuint64m1_t gcd_rt = a;

            vuint64m1_t value = __riscv_vadd_vv_u64m1(gcd_up, gcd_dn, vl);
            value = __riscv_vadd_vv_u64m1(value, gcd_lt, vl);
            value = __riscv_vadd_vv_u64m1(value, gcd_rt, vl);

            __riscv_vse64_v_u64m1((unsigned long long *)(dst_row + c), value, vl);
            vsum = __riscv_vadd_vv_u64m1(vsum, value, vl);

            c += (int)vl;
        }
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vsum, vzero, vlmax);
    unsigned long long total_u = __riscv_vmv_x_s_u64m1_u64(vred);
    return (long long)total_u;
}
