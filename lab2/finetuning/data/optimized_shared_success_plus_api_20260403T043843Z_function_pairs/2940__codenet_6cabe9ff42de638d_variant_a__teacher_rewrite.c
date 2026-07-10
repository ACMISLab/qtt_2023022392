/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2940
 * Dataset record id: teacher::codenet_6cabe9ff42de638d_variant_a::grounded_direct_v1
 * sample_id: codenet_6cabe9ff42de638d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long synchronize_strided_reduction(const int *x, const int *y, int len, int stride_x, int stride_y) {
    if (x == 0 || y == 0 || len <= 0 || stride_x <= 0 || stride_y <= 0) {
        return -1;
    }

    int ix = 0;
    int iy = 0;
    long long acc_x = *(x + ix);
    long long acc_y = *(y + iy);

    ix += stride_x;
    iy += stride_y;

    while (acc_x != acc_y) {
        while (acc_x < acc_y && ix < len) {
            acc_x += *(x + ix);
            ix += stride_x;
        }
        while (acc_y < acc_x && iy < len) {
            acc_y += y[iy];
            iy += stride_y;
        }

        if (acc_x == acc_y) {
            break;
        }

        if (acc_x < acc_y) {
            if (ix >= len) {
                break;
            }
            acc_x += x[ix];
            ix += stride_x;
        } else {
            if (iy >= len) {
                break;
            }
            acc_y += *(y + iy);
            iy += stride_y;
        }
    }

    return (acc_x == acc_y) ? acc_x : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long synchronize_strided_reduction(const int *x, const int *y, int len, int stride_x, int stride_y)
{
    if (x == 0 || y == 0 || len <= 0 || stride_x <= 0 || stride_y <= 0) {
        return -1;
    }

    int ix = 0;
    int iy = 0;
    long long acc_x = (long long)x[ix];
    long long acc_y = (long long)y[iy];

    ix += stride_x;
    iy += stride_y;

    const ptrdiff_t byte_stride_x = (ptrdiff_t)stride_x * (ptrdiff_t)sizeof(int);
    const ptrdiff_t byte_stride_y = (ptrdiff_t)stride_y * (ptrdiff_t)sizeof(int);

    while (acc_x != acc_y) {
        while (acc_x < acc_y && ix < len) {
            const int rem = ((len - 1 - ix) / stride_x) + 1;
            size_t vl = __riscv_vsetvl_e64m2((size_t)rem);

            const vint32m1_t vx32 = __riscv_vlse32_v_i32m1(x + ix, byte_stride_x, vl);
            const vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx32, vl);

            vint64m2_t scan = vx64;
            const vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                const vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero, scan, offset, vl);
                scan = __riscv_vadd_vv_i64m2(scan, shifted, vl);
            }

            const long long diff = acc_y - acc_x;
            const vbool32_t ge = __riscv_vmsge_vx_i64m2_b32(scan, (int64_t)diff, vl);
            const long first = __riscv_vfirst_m_b32(ge, vl);

            if (first < 0) {
                const long long sum_all = __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(scan, vl - 1, vl));
                acc_x += sum_all;
                ix += (int)vl * stride_x;
            } else {
                const long long prefix =
                    __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(scan, (size_t)first, vl));
                acc_x += prefix;
                ix += ((int)first + 1) * stride_x;
                break;
            }
        }

        while (acc_y < acc_x && iy < len) {
            const int rem = ((len - 1 - iy) / stride_y) + 1;
            size_t vl = __riscv_vsetvl_e64m2((size_t)rem);

            const vint32m1_t vy32 = __riscv_vlse32_v_i32m1(y + iy, byte_stride_y, vl);
            const vint64m2_t vy64 = __riscv_vsext_vf2_i64m2(vy32, vl);

            vint64m2_t scan = vy64;
            const vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                const vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero, scan, offset, vl);
                scan = __riscv_vadd_vv_i64m2(scan, shifted, vl);
            }

            const long long diff = acc_x - acc_y;
            const vbool32_t ge = __riscv_vmsge_vx_i64m2_b32(scan, (int64_t)diff, vl);
            const long first = __riscv_vfirst_m_b32(ge, vl);

            if (first < 0) {
                const long long sum_all = __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(scan, vl - 1, vl));
                acc_y += sum_all;
                iy += (int)vl * stride_y;
            } else {
                const long long prefix =
                    __riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(scan, (size_t)first, vl));
                acc_y += prefix;
                iy += ((int)first + 1) * stride_y;
                break;
            }
        }

        if (acc_x == acc_y) {
            break;
        }

        if (acc_x < acc_y) {
            if (ix >= len) {
                break;
            }
            acc_x += (long long)x[ix];
            ix += stride_x;
        } else {
            if (iy >= len) {
                break;
            }
            acc_y += (long long)y[iy];
            iy += stride_y;
        }
    }

    return (acc_x == acc_y) ? acc_x : -1;
}
