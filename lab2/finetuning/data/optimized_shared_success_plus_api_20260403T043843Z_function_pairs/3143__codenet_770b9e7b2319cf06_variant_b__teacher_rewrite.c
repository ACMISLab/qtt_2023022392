/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3143
 * Dataset record id: teacher::codenet_770b9e7b2319cf06_variant_b::grounded_direct_v1
 * sample_id: codenet_770b9e7b2319cf06_variant_b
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
int accumulate_neighborhood_gcd(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int out_idx = r * dst_stride + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[out_idx] = 0;
                c++;
                continue;
            }

            int center = src[r * src_stride + c];
            if (center < 0) {
                center = -center;
            }

            int total = 0;
            int dr = -1;
            while (dr <= 1) {
                int dc = -1;
                while (dc <= 1) {
                    int neighbor = src[(r + dr) * src_stride + (c + dc)];
                    if (neighbor < 0) {
                        neighbor = -neighbor;
                    }

                    int x = center;
                    int y = neighbor;
                    while (y != 0) {
                        int next = x % y;
                        x = y;
                        y = next;
                    }
                    total += x;
                    dc++;
                }
                dr++;
            }

            dst[out_idx] = total;
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_neighborhood_gcd(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), __riscv_vmv_v_x_i32m1(0, vl), vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *rowm1 = src + (r - 1) * src_stride;
        const int *row0 = src + r * src_stride;
        const int *rowp1 = src + (r + 1) * src_stride;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t cs = __riscv_vsra_vx_i32m1(vcenter, 31, vl);
            vint32m1_t cabs =
                __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vcenter, cs, vl), cs, vl);

            vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);

            const int *rows[3] = { rowm1, row0, rowp1 };
            for (int rr = 0; rr < 3; ++rr) {
                const int *rp = rows[rr] + c;
                for (int dc = -1; dc <= 1; ++dc) {
                    vint32m1_t vneigh = __riscv_vle32_v_i32m1((const int32_t *)(rp + dc), vl);
                    vint32m1_t ns = __riscv_vsra_vx_i32m1(vneigh, 31, vl);
                    vint32m1_t nabs =
                        __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vneigh, ns, vl), ns, vl);

                    vint32m1_t a = cabs;
                    vint32m1_t b = nabs;
                    while (1) {
                        vbool32_t b_ne0 = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                        if (__riscv_vfirst_m_b32(b_ne0, vl) < 0) {
                            break;
                        }
                        vint32m1_t rrem = __riscv_vrem_vv_i32m1_m(b_ne0, a, b, vl);
                        a = __riscv_vmerge_vvm_i32m1(a, b, b_ne0, vl);
                        b = __riscv_vmerge_vvm_i32m1(b, rrem, b_ne0, vl);
                    }

                    vtotal = __riscv_vadd_vv_i32m1(vtotal, a, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), vtotal, vl);
            c += (int)vl;
        }
    }

    return 0;
}
