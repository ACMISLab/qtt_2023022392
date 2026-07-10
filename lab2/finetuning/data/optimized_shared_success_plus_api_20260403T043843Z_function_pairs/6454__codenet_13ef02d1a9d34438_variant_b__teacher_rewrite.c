/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6454
 * Dataset record id: teacher::codenet_13ef02d1a9d34438_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_13ef02d1a9d34438_variant_b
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
int neighborhood_sum_gcd(const int *mat, int rows, int cols, int stride, int *sums)
{
    if (mat == 0 || sums == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int out_pos = 0;
    int row = 1;
    int g = 0;

    while (row < rows - 1) {
        int col = 1;
        while (col < cols - 1) {
            int base = row * stride + col;
            int sum =
                mat[base - stride - 1] + mat[base - stride] + mat[base - stride + 1] +
                mat[base - 1]          + mat[base]          + mat[base + 1] +
                mat[base + stride - 1] + mat[base + stride] + mat[base + stride + 1];

            sums[out_pos] = sum;
            out_pos++;

            int a = sum < 0 ? -sum : sum;
            int b = g < 0 ? -g : g;

            if (b == 0) {
                g = a;
            } else {
                while (b > 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }

            col++;
        }
        row++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_sum_gcd(const int *mat, int rows, int cols, int stride, int *sums)
{
    if (mat == 0 || sums == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    int out_pos = 0;
    int row = 1;

    const int count = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vg = __riscv_vmv_v_x_u32m1(0u, vlmax);

    while (row < rows - 1) {
        int i = 0;
        const int *r0 = mat + (row - 1) * stride;
        const int *r1 = mat + row * stride;
        const int *r2 = mat + (row + 1) * stride;

        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int col = 1 + i;

            vint32m1_t v00 = __riscv_vle32_v_i32m1(r0 + col - 1, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(r0 + col, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(r0 + col + 1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(r1 + col - 1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(r1 + col, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(r1 + col + 1, vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(r2 + col - 1, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(r2 + col, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(r2 + col + 1, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(v00, v01, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v02, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v10, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v11, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v12, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v20, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v21, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v22, vl);

            __riscv_vse32_v_i32m1(sums + out_pos, sumv, vl);

            vint32m1_t sgn = __riscv_vsra_vx_i32m1(sumv, 31, vl);
            vint32m1_t ax = __riscv_vxor_vv_i32m1(sumv, sgn, vl);
            vint32m1_t abs32 = __riscv_vsub_vv_i32m1(ax, sgn, vl);
            vuint32m1_t vabs = __riscv_vreinterpret_v_i32m1_u32m1(abs32);

            vuint32m1_t a = vg;
            vuint32m1_t b = vabs;
            vbool32_t active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vuint32m1_t r = __riscv_vremu_vv_u32m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, active, vl);
                active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }

            if (vl == vlmax) {
                vg = a;
            } else {
                vbool32_t m_upd = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vlmax);
                vg = __riscv_vmerge_vvm_u32m1(vg, a, m_upd, vlmax);
            }

            out_pos += (int)vl;
            i += (int)vl;
        }

        row++;
    }

    size_t vl_reduce = vlmax;
    vuint32m1_t gvec = vg;
    while (vl_reduce > 1) {
        size_t half = (vl_reduce + 1u) >> 1;
        vuint32m1_t other = __riscv_vslidedown_vx_u32m1(gvec, (uint32_t)half, vl_reduce);

        vuint32m1_t a = gvec;
        vuint32m1_t b = other;
        vbool32_t active = __riscv_vmsne_vx_u32m1_b32(b, 0u, half);
        while (__riscv_vfirst_m_b32(active, half) >= 0) {
            vuint32m1_t r = __riscv_vremu_vv_u32m1_m(active, a, b, half);
            a = __riscv_vmerge_vvm_u32m1(a, b, active, half);
            b = __riscv_vmerge_vvm_u32m1(b, r, active, half);
            active = __riscv_vmsne_vx_u32m1_b32(b, 0u, half);
        }

        gvec = a;
        vl_reduce = half;
    }

    return (int)__riscv_vmv_x_s_u32m1_u32(gvec);
}
