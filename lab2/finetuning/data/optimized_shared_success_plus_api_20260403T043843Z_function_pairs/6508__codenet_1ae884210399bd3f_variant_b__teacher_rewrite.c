/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6508
 * Dataset record id: teacher::codenet_1ae884210399bd3f_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1ae884210399bd3f_variant_b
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
int neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int acc = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    int v = src[rr * stride + cc];
                    if (v < 0) {
                        v = -v;
                    }

                    int a = acc;
                    int b = v;
                    while (b != 0) {
                        int t = a % b;
                        a = b;
                        b = t;
                    }
                    acc = a;
                    cc++;
                }
                rr++;
            }

            dst[r * stride + c] = acc;
            c++;
        }
        r++;
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (cols <= 2) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int acc = 0;
                int rr = r0;
                while (rr <= r1) {
                    int cc = c0;
                    while (cc <= c1) {
                        int v = src[rr * stride + cc];
                        if (v < 0) {
                            v = -v;
                        }

                        int a = acc;
                        int b = v;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        acc = a;
                        cc++;
                    }
                    rr++;
                }

                dst[r * stride + c] = acc;
                c++;
            }
            r++;
        }
        return rows * cols;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        const int out_base = r * stride;

        {
            int acc = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row = src + rr * stride;
                for (int cc = 0; cc <= 1; ++cc) {
                    int v = row[cc];
                    if (v < 0) {
                        v = -v;
                    }
                    int a = acc;
                    int b = v;
                    while (b != 0) {
                        int t = a % b;
                        a = b;
                        b = t;
                    }
                    acc = a;
                }
            }
            dst[out_base] = acc;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r1; ++rr) {
                const int *base = src + rr * stride;

                vint32m1_t vleft = __riscv_vle32_v_i32m1(base + c - 1, vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(base + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(base + c + 1, vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vleft, 0, vl);
                vleft = __riscv_vmerge_vvm_i32m1(vleft, __riscv_vneg_v_i32m1(vleft, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(vmid, 0, vl);
                vmid = __riscv_vmerge_vvm_i32m1(vmid, __riscv_vneg_v_i32m1(vmid, vl), mneg, vl);
                mneg = __riscv_vmslt_vx_i32m1_b32(vright, 0, vl);
                vright = __riscv_vmerge_vvm_i32m1(vright, __riscv_vneg_v_i32m1(vright, vl), mneg, vl);

                {
                    vint32m1_t a = vacc;
                    vint32m1_t b = vleft;
                    vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                        vint32m1_t anew = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                        vint32m1_t bnew = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                        a = anew;
                        b = bnew;
                        active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    }
                    vacc = a;
                }

                {
                    vint32m1_t a = vacc;
                    vint32m1_t b = vmid;
                    vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                        vint32m1_t anew = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                        vint32m1_t bnew = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                        a = anew;
                        b = bnew;
                        active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    }
                    vacc = a;
                }

                {
                    vint32m1_t a = vacc;
                    vint32m1_t b = vright;
                    vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                        vint32m1_t anew = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                        vint32m1_t bnew = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                        a = anew;
                        b = bnew;
                        active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                    }
                    vacc = a;
                }
            }

            __riscv_vse32_v_i32m1(dst + out_base + c, vacc, vl);
            c += (int)vl;
        }

        {
            int acc = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row = src + rr * stride;
                for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                    int v = row[cc];
                    if (v < 0) {
                        v = -v;
                    }
                    int a = acc;
                    int b = v;
                    while (b != 0) {
                        int t = a % b;
                        a = b;
                        b = t;
                    }
                    acc = a;
                }
            }
            dst[out_base + (cols - 1)] = acc;
        }
    }

    return rows * cols;
}
