/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2717
 * Dataset record id: teacher::codenet_646c725ab6cb9fac_variant_b::grounded_direct_v1
 * sample_id: codenet_646c725ab6cb9fac_variant_b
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
int neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    int coprime_cells = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int g = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    long long raw = src[rr * cols + cc];
                    if (raw < 0) {
                        raw = -raw;
                    }
                    if (raw > 2147483647LL) {
                        raw = 2147483647LL;
                    }

                    int x = (int)raw;
                    if (g == 0) {
                        g = x;
                    } else if (x != 0) {
                        int a = g;
                        int b = x;
                        while (b != 0) {
                            a %= b;
                            int t = a;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * cols + c] = g;
            if (g == 1) {
                coprime_cells++;
            }
            c++;
        }
        r++;
    }

    return coprime_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int coprime_cells = 0;

    const int do_vec = (cols > 3);
    size_t vl = 0;
    vint32m1_t vzero;
    vint32m1_t vone;
    vint32m1_t vmax;
    vint32m1_t vcnt;

    if (do_vec) {
        vl = __riscv_vsetvl_e32m1((size_t)(cols - 2));
        vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vone = __riscv_vmv_v_x_i32m1(1, vl);
        vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
        vcnt = vzero;
    }

    for (int r = 0; r < rows; ++r) {
        const int r0 = (r > 0) ? (r - 1) : r;
        const int r1 = (r + 1 < rows) ? (r + 1) : r;

        {
            const int c = 0;
            const int c0 = 0;
            const int c1 = (cols > 1) ? 1 : 0;
            int g = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    long long raw = src[rr * cols + cc];
                    if (raw < 0) raw = -raw;
                    if (raw > 2147483647LL) raw = 2147483647LL;
                    int x = (int)raw;

                    if (g == 0) {
                        g = x;
                    } else if (x != 0) {
                        int a = g;
                        int b = x;
                        while (b != 0) {
                            a %= b;
                            int t = a;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }
            dst[r * cols + c] = g;
            coprime_cells += (g == 1);
        }

        if (do_vec) {
            const int interior_end = cols - 2;
            const int c_last_full = (cols - 1) - (int)vl;
            int c = 1;

            for (; c <= c_last_full; c += (int)vl) {
                vint32m1_t g = vzero;
                int have_g = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *base = src + rr * cols + c;

                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(base - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(base + 0), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);

                    {
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vlft, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(vlft, vl);
                        vlft = __riscv_vmerge_vvm_i32m1(vlft, vneg, mneg, vl);
                        vbool32_t mmin = __riscv_vmslt_vx_i32m1_b32(vlft, 0, vl);
                        vlft = __riscv_vmerge_vvm_i32m1(vlft, vmax, mmin, vl);
                    }
                    {
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vmid, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(vmid, vl);
                        vmid = __riscv_vmerge_vvm_i32m1(vmid, vneg, mneg, vl);
                        vbool32_t mmin = __riscv_vmslt_vx_i32m1_b32(vmid, 0, vl);
                        vmid = __riscv_vmerge_vvm_i32m1(vmid, vmax, mmin, vl);
                    }
                    {
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vrgt, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(vrgt, vl);
                        vrgt = __riscv_vmerge_vvm_i32m1(vrgt, vneg, mneg, vl);
                        vbool32_t mmin = __riscv_vmslt_vx_i32m1_b32(vrgt, 0, vl);
                        vrgt = __riscv_vmerge_vvm_i32m1(vrgt, vmax, mmin, vl);
                    }

                    vint32m1_t row_g;
                    {
                        vint32m1_t a = vlft;
                        vint32m1_t b = vmid;
                        for (;;) {
                            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                            if (__riscv_vcpop_m_b32(mb, vl) == 0) break;
                            vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(vone, b, mb, vl);
                            vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);
                            a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                            b = __riscv_vmerge_vvm_i32m1(b, rem, mb, vl);
                        }
                        row_g = a;
                    }
                    {
                        vint32m1_t a = row_g;
                        vint32m1_t b = vrgt;
                        for (;;) {
                            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                            if (__riscv_vcpop_m_b32(mb, vl) == 0) break;
                            vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(vone, b, mb, vl);
                            vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);
                            a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                            b = __riscv_vmerge_vvm_i32m1(b, rem, mb, vl);
                        }
                        row_g = a;
                    }

                    if (!have_g) {
                        g = row_g;
                        have_g = 1;
                    } else {
                        vint32m1_t a = g;
                        vint32m1_t b = row_g;
                        for (;;) {
                            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                            if (__riscv_vcpop_m_b32(mb, vl) == 0) break;
                            vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(vone, b, mb, vl);
                            vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);
                            a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                            b = __riscv_vmerge_vvm_i32m1(b, rem, mb, vl);
                        }
                        g = a;
                    }
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), g, vl);

                vbool32_t mone = __riscv_vmseq_vx_i32m1_b32(g, 1, vl);
                vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vzero, vone, mone, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vdelta, vl);
            }

            for (; c <= interior_end; ++c) {
                int c0 = c - 1;
                int c1 = c + 1;
                int g = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        long long raw = src[rr * cols + cc];
                        if (raw < 0) raw = -raw;
                        if (raw > 2147483647LL) raw = 2147483647LL;
                        int x = (int)raw;

                        if (g == 0) {
                            g = x;
                        } else if (x != 0) {
                            int a = g;
                            int b = x;
                            while (b != 0) {
                                a %= b;
                                int t = a;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }
                dst[r * cols + c] = g;
                coprime_cells += (g == 1);
            }
        } else {
            for (int c = 1; c < cols - 1; ++c) {
                int c0 = c - 1;
                int c1 = c + 1;
                int g = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        long long raw = src[rr * cols + cc];
                        if (raw < 0) raw = -raw;
                        if (raw > 2147483647LL) raw = 2147483647LL;
                        int x = (int)raw;

                        if (g == 0) {
                            g = x;
                        } else if (x != 0) {
                            int a = g;
                            int b = x;
                            while (b != 0) {
                                a %= b;
                                int t = a;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }
                dst[r * cols + c] = g;
                coprime_cells += (g == 1);
            }
        }

        if (cols > 1) {
            const int c = cols - 1;
            const int c0 = c - 1;
            const int c1 = c;
            int g = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    long long raw = src[rr * cols + cc];
                    if (raw < 0) raw = -raw;
                    if (raw > 2147483647LL) raw = 2147483647LL;
                    int x = (int)raw;

                    if (g == 0) {
                        g = x;
                    } else if (x != 0) {
                        int a = g;
                        int b = x;
                        while (b != 0) {
                            a %= b;
                            int t = a;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }
            dst[r * cols + c] = g;
            coprime_cells += (g == 1);
        }
    }

    if (do_vec) {
        vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
        coprime_cells += __riscv_vmv_x_s_i32m1_i32(vtotal);
    }

    return coprime_cells;
}
