/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2226
 * Dataset record id: teacher::codenet_50a3f67ec468f815_variant_b::grounded_direct_v1
 * sample_id: codenet_50a3f67ec468f815_variant_b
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
int compute_block_gcd_map(const int *matrix, int rows, int cols, int stride,
                          int block_h, int block_w, int *gcd_map)
{
    if (matrix == 0 || gcd_map == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;
    int br = 0;
    long long total = 0;

    while (br < out_rows) {
        int bc = 0;
        while (bc < out_cols) {
            int r0 = br * block_h;
            int c0 = bc * block_w;
            int r1 = r0 + block_h;
            int c1 = c0 + block_w;
            if (r1 > rows) r1 = rows;
            if (c1 > cols) c1 = cols;

            unsigned int g = 0;
            int r = r0;
            while (r < r1) {
                int c = c0;
                while (c < c1) {
                    int v = matrix[r * stride + c];
                    unsigned int mag = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                    if (mag != 0u) {
                        if (g == 0u) {
                            g = mag;
                        } else {
                            unsigned int x = g;
                            unsigned int y = mag;
                            while (y != 0u) {
                                unsigned int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    c++;
                }
                r++;
            }

            int out_value = (g > 2147483647u) ? 2147483647 : (int)g;
            gcd_map[br * out_cols + bc] = out_value;
            total += out_value;
            bc++;
        }
        br++;
    }

    if (total > 2147483647LL) {
        return 2147483647;
    }
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_gcd_map(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int *gcd_map)
{
    if (matrix == 0 || gcd_map == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;
    int br = 0;
    long long total = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    while (br < out_rows) {
        int bc = 0;
        while (bc < out_cols) {
            int r0 = br * block_h;
            int c0 = bc * block_w;
            int r1 = r0 + block_h;
            int c1 = c0 + block_w;
            if (r1 > rows) r1 = rows;
            if (c1 > cols) c1 = cols;

            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);
            int r = r0;
            while (r < r1) {
                int c = c0;
                const int *row_ptr = matrix + r * stride;
                while (c < c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c));
                    vuint32m1_t vraw = __riscv_vle32_v_u32m1((const uint32_t *)(row_ptr + c), vl);

                    vuint32m1_t vsign = __riscv_vsrl_vx_u32m1(vraw, 31, vl);
                    vbool32_t mneg = __riscv_vmsne_vx_u32m1_b32(vsign, 0u, vl);
                    vuint32m1_t vnot = __riscv_vxor_vx_u32m1(vraw, 0xFFFFFFFFu, vl);
                    vuint32m1_t vneg = __riscv_vadd_vx_u32m1(vnot, 1u, vl);
                    vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vraw, vneg, mneg, vl);

                    vuint32m1_t a = vacc;
                    vuint32m1_t b = vmag;
                    for (;;) {
                        vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                        if (__riscv_vcpop_m_b32(mb, vl) == 0) {
                            break;
                        }
                        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
                        vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, mb, vl);
                        vuint32m1_t rem = __riscv_vremu_vv_u32m1(a, b_safe, vl);
                        a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                        b = __riscv_vmerge_vvm_u32m1(b, rem, mb, vl);
                    }
                    vacc = a;
                    c += (int)vl;
                }
                r++;
            }

            {
                unsigned int lane_buf[vlmax];
                __riscv_vse32_v_u32m1(lane_buf, vacc, vlmax);

                unsigned int g = 0;
                for (size_t i = 0; i < vlmax; ++i) {
                    unsigned int mag = lane_buf[i];
                    if (mag != 0u) {
                        if (g == 0u) {
                            g = mag;
                        } else {
                            unsigned int x = g;
                            unsigned int y = mag;
                            while (y != 0u) {
                                unsigned int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                        if (g == 1u) {
                            break;
                        }
                    }
                }

                int out_value = (g > 2147483647u) ? 2147483647 : (int)g;
                gcd_map[br * out_cols + bc] = out_value;
                total += out_value;
            }

            bc++;
        }
        br++;
    }

    if (total > 2147483647LL) {
        return 2147483647;
    }
    return (int)total;
}
