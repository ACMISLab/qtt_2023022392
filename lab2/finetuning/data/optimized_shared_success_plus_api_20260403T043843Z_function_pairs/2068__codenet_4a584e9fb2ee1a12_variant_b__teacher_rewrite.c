/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2068
 * Dataset record id: teacher::codenet_4a584e9fb2ee1a12_variant_b::grounded_direct_v1
 * sample_id: codenet_4a584e9fb2ee1a12_variant_b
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
void accumulate_gcd_neighborhood(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int center = src[r * cols + c];
            if (center < 0) {
                center = -center;
            }

            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr * cols + cc];
                        if (v < 0) {
                            v = -v;
                        }

                        int a = center;
                        int b = v;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        sum += a;
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_gcd_neighborhood(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            int center = src[r * cols + c];
            if (center < 0) {
                center = -center;
            }

            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr * cols + cc];
                        if (v < 0) {
                            v = -v;
                        }

                        int a = center;
                        int b = v;
                        while (b != 0) {
                            int t = a % b;
                            a = b;
                            b = t;
                        }
                        sum += a;
                    }
                }
            }
            dst[r * cols + c] = sum;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const uint32_t *center_p = (const uint32_t *)(src + r * cols + c);
            vuint32m1_t vcenter = __riscv_vle32_v_u32m1(center_p, vl);
            vbool32_t mneg_center = __riscv_vmsgtu_vx_u32m1_b32(vcenter, 2147483647u, vl);
            vuint32m1_t vcenter_neg = __riscv_vrsub_vx_u32m1(vcenter, 0u, vl);
            vuint32m1_t vcenter_abs = __riscv_vmerge_vvm_u32m1(vcenter, vcenter_neg, mneg_center, vl);

            vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0u, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    const uint32_t *np = (const uint32_t *)(src + (r + dr) * cols + (c + dc));
                    vuint32m1_t vneigh = __riscv_vle32_v_u32m1(np, vl);
                    vbool32_t mneg = __riscv_vmsgtu_vx_u32m1_b32(vneigh, 2147483647u, vl);
                    vuint32m1_t vneigh_neg = __riscv_vrsub_vx_u32m1(vneigh, 0u, vl);
                    vneigh = __riscv_vmerge_vvm_u32m1(vneigh, vneigh_neg, mneg, vl);

                    vuint32m1_t a = vcenter_abs;
                    vuint32m1_t b = vneigh;
                    vbool32_t active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        vuint32m1_t t = __riscv_vremu_vv_u32m1(a, b, vl);
                        a = __riscv_vmerge_vvm_u32m1(a, b, active, vl);
                        b = __riscv_vmerge_vvm_u32m1(b, t, active, vl);
                        active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                    }

                    vsum = __riscv_vadd_vv_u32m1(vsum, a, vl);
                }
            }

            __riscv_vse32_v_u32m1((uint32_t *)(dst + r * cols + c), vsum, vl);

            c += (int)vl;
        }
    }
}
