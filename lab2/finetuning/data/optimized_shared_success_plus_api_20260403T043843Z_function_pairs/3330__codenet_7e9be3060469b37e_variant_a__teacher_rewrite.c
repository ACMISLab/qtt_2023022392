/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3330
 * Dataset record id: teacher::codenet_7e9be3060469b37e_variant_a::grounded_direct_v1
 * sample_id: codenet_7e9be3060469b37e_variant_a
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
int fuse_stride_clamp_prefix(const int *input, int *output, int n, int stride, int clamp_hi) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int prefix = 0;
    for (int i = 0; i < n; ++i) {
        int v = input[i * stride] + (i + 1);
        if (v > clamp_hi) {
            v = clamp_hi;
        } else if (v < -clamp_hi) {
            v = -clamp_hi;
        }

        prefix += v;
        output[i] = prefix;
    }

    return prefix;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_stride_clamp_prefix(const int *input, int *output, int n, int stride, int clamp_hi)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    const int clamp_lo = -clamp_hi;

    int prefix = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (unsigned int)(i + 1), vl);
        vint32m1_t vadd = __riscv_vreinterpret_v_u32m1_i32m1(vindex);

        vint32m1_t v = __riscv_vadd_vv_i32m1(vin, vadd, vl);
        v = __riscv_vmin_vx_i32m1(v, clamp_hi, vl);
        v = __riscv_vmax_vx_i32m1(v, clamp_lo, vl);

        vint32m1_t scan = v;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = scan;
            for (size_t j = 0; j < offset; ++j) {
                shifted = __riscv_vslide1up_vx_i32m1(shifted, 0, vl);
            }
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        scan = __riscv_vadd_vx_i32m1(scan, prefix, vl);
        __riscv_vse32_v_i32m1(output + i, scan, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(scan, vl - 1, vl);
        prefix = __riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    return prefix;
}
