/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3355
 * Dataset record id: teacher::codenet_7fbc1395dcbe0071_variant_b::grounded_direct_v1
 * sample_id: codenet_7fbc1395dcbe0071_variant_b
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
int normalize_matrix_interior_by_neighbor_gcd(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    int r, c;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    r = 0;
    while (r < rows) {
        c = 0;
        while (c < cols) {
            dst[r * dst_stride + c] = src[r * src_stride + c];
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    r = 1;
    while (r < rows - 1) {
        c = 1;
        while (c < cols - 1) {
            long long v[5];
            long long g;
            int k;

            v[0] = src[r * src_stride + c];
            v[1] = src[(r - 1) * src_stride + c];
            v[2] = src[(r + 1) * src_stride + c];
            v[3] = src[r * src_stride + (c - 1)];
            v[4] = src[r * src_stride + (c + 1)];

            k = 0;
            while (k < 5) {
                if (v[k] < 0) {
                    v[k] = -v[k];
                }
                k++;
            }

            g = v[0];
            k = 1;
            while (k < 5) {
                long long b = v[k];
                while (b != 0) {
                    long long rem = g % b;
                    g = b;
                    b = rem;
                }
                k++;
            }

            if (g != 0) {
                dst[r * dst_stride + c] = (int)(src[r * src_stride + c] / g);
            } else {
                dst[r * dst_stride + c] = 0;
            }

            c++;
        }
        r++;
    }

    return (rows - 2) * (cols - 2);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_matrix_interior_by_neighbor_gcd(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    int r, c;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    for (r = 0; r < rows; r++) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + r * src_stride + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), v, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (r = 1; r < rows - 1; r++) {
        const int *row = src + (ptrdiff_t)r * (ptrdiff_t)src_stride;
        const int *row_up = src + (ptrdiff_t)(r - 1) * (ptrdiff_t)src_stride;
        const int *row_dn = src + (ptrdiff_t)(r + 1) * (ptrdiff_t)src_stride;
        int *out_row = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;
        c = 1;
        while (c < cols - 1) {
            size_t avl = (size_t)((cols - 1) - c);
            size_t vl = __riscv_vsetvl_e64m2(avl);

            vint32m1_t vc32 = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
            vint32m1_t vu32 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t vd32 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
            vint32m1_t vl32 = __riscv_vle32_v_i32m1((const int32_t *)(row + (c - 1)), vl);
            vint32m1_t vr32 = __riscv_vle32_v_i32m1((const int32_t *)(row + (c + 1)), vl);

            vint64m2_t center = __riscv_vwadd_vx_i64m2(vc32, 0, vl);
            vint64m2_t g = center;
            vbool32_t mg = __riscv_vmslt_vx_i64m2_b32(g, 0, vl);
            g = __riscv_vmerge_vvm_i64m2(g, __riscv_vneg_v_i64m2(g, vl), mg, vl);

            vint64m2_t b = __riscv_vwadd_vx_i64m2(vu32, 0, vl);
            vbool32_t mb = __riscv_vmslt_vx_i64m2_b32(b, 0, vl);
            b = __riscv_vmerge_vvm_i64m2(b, __riscv_vneg_v_i64m2(b, vl), mb, vl);
            vbool32_t active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vint64m2_t rvec = __riscv_vrem_vv_i64m2_m(active, g, b, vl);
                g = __riscv_vmerge_vvm_i64m2(g, b, active, vl);
                b = __riscv_vmerge_vvm_i64m2(b, rvec, active, vl);
                active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            }

            b = __riscv_vwadd_vx_i64m2(vd32, 0, vl);
            mb = __riscv_vmslt_vx_i64m2_b32(b, 0, vl);
            b = __riscv_vmerge_vvm_i64m2(b, __riscv_vneg_v_i64m2(b, vl), mb, vl);
            active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vint64m2_t rvec = __riscv_vrem_vv_i64m2_m(active, g, b, vl);
                g = __riscv_vmerge_vvm_i64m2(g, b, active, vl);
                b = __riscv_vmerge_vvm_i64m2(b, rvec, active, vl);
                active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            }

            b = __riscv_vwadd_vx_i64m2(vl32, 0, vl);
            mb = __riscv_vmslt_vx_i64m2_b32(b, 0, vl);
            b = __riscv_vmerge_vvm_i64m2(b, __riscv_vneg_v_i64m2(b, vl), mb, vl);
            active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vint64m2_t rvec = __riscv_vrem_vv_i64m2_m(active, g, b, vl);
                g = __riscv_vmerge_vvm_i64m2(g, b, active, vl);
                b = __riscv_vmerge_vvm_i64m2(b, rvec, active, vl);
                active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            }

            b = __riscv_vwadd_vx_i64m2(vr32, 0, vl);
            mb = __riscv_vmslt_vx_i64m2_b32(b, 0, vl);
            b = __riscv_vmerge_vvm_i64m2(b, __riscv_vneg_v_i64m2(b, vl), mb, vl);
            active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vint64m2_t rvec = __riscv_vrem_vv_i64m2_m(active, g, b, vl);
                g = __riscv_vmerge_vvm_i64m2(g, b, active, vl);
                b = __riscv_vmerge_vvm_i64m2(b, rvec, active, vl);
                active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            }

            vbool32_t gz = __riscv_vmseq_vx_i64m2_b32(g, 0, vl);
            vint64m2_t div = __riscv_vmerge_vvm_i64m2(g, __riscv_vmv_v_x_i64m2(1, vl), gz, vl);
            vint64m2_t q64 = __riscv_vdiv_vv_i64m2(center, div, vl);
            vint32m1_t q32 = __riscv_vnsra_wx_i32m1(q64, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), q32, vl);
            c += (int)vl;
        }
    }

    return (rows - 2) * (cols - 2);
}
