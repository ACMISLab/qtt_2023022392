/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4193
 * Dataset record id: teacher::codenet_a0c9436cd60c7ba9_variant_b::grounded_direct_v1
 * sample_id: codenet_a0c9436cd60c7ba9_variant_b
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
int neighborhood_gcd_filter(const int *src, int rows, int cols, int *dst) {
    int total = 0;
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int g = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = src[rr * cols + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v == 0) {
                        continue;
                    }

                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }

            dst[r * cols + c] = g;
            total += g;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_filter(const int *src, int rows, int cols, int *dst)
{
    int total = 0;
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        if (rows < 3 || cols < 3 || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int g = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = src[rr * cols + cc];
                        if (v < 0) {
                            v = -v;
                        }
                        if (v == 0) {
                            continue;
                        }
                        if (g == 0) {
                            g = v;
                        } else {
                            int a = g;
                            int b = v;
                            while (b != 0) {
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }
                dst[r * cols + c] = g;
                total += g;
            }
            continue;
        }

        {
            int c = 0;
            int g = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[rr * cols + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v == 0) {
                        continue;
                    }
                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }
            dst[r * cols] = g;
            total += g;
        }

        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;
        int *dst_row = dst + r * cols;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + (c - 1)), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + (c + 1)), vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + (c - 1)), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + (c + 1)), vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + (c - 1)), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + (c + 1)), vl);

            vbool32_t m;
            vint32m1_t vneg;

            m = __riscv_vmslt_vx_i32m1_b32(v00, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v00, 0, vl);
            v00 = __riscv_vmerge_vvm_i32m1(v00, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v01, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v01, 0, vl);
            v01 = __riscv_vmerge_vvm_i32m1(v01, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v02, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v02, 0, vl);
            v02 = __riscv_vmerge_vvm_i32m1(v02, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v10, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v10, 0, vl);
            v10 = __riscv_vmerge_vvm_i32m1(v10, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v11, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v11, 0, vl);
            v11 = __riscv_vmerge_vvm_i32m1(v11, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v12, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v12, 0, vl);
            v12 = __riscv_vmerge_vvm_i32m1(v12, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v20, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v20, 0, vl);
            v20 = __riscv_vmerge_vvm_i32m1(v20, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v21, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v21, 0, vl);
            v21 = __riscv_vmerge_vvm_i32m1(v21, vneg, m, vl);
            m = __riscv_vmslt_vx_i32m1_b32(v22, 0, vl);
            vneg = __riscv_vrsub_vx_i32m1(v22, 0, vl);
            v22 = __riscv_vmerge_vvm_i32m1(v22, vneg, m, vl);

            vint32m1_t g = v00;
            for (int k = 0; k < 8; ++k) {
                vint32m1_t b = v01;
                switch (k) {
                case 0: b = v01; break;
                case 1: b = v02; break;
                case 2: b = v10; break;
                case 3: b = v11; break;
                case 4: b = v12; break;
                case 5: b = v20; break;
                case 6: b = v21; break;
                default: b = v22; break;
                }
                vint32m1_t a = g;
                vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mb, a, b, vl);
                    a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_i32m1(b, rem, mb, vl);
                    mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                }
                g = a;
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), g, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, g, vl);

            c += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vlmax);
        total += __riscv_vmv_x_s_i32m1_i32(red);

        {
            int c = cols - 1;
            int g = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[rr * cols + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v == 0) {
                        continue;
                    }
                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }
            dst[r * cols + c] = g;
            total += g;
        }
    }

    return total;
}
