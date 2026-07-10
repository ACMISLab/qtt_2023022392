/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1727
 * Dataset record id: teacher::codenet_3dd1bf70203b99b6_variant_a::grounded_direct_v1
 * sample_id: codenet_3dd1bf70203b99b6_variant_a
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
int build_strided_prefix(const int *data, const unsigned char *mask, int *out, int n, int stride, int adjust)
{
    if (data == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int running = 0;
    for (int i = 0; i < n; ++i) {
        int v = data[idx];
        idx += stride;

        if (mask != 0 && mask[i]) {
            running += v + adjust;
        } else if ((i & 1) == 0) {
            running += v;
        } else {
            running -= v / 2;
        }

        out[i] = running;
    }

    for (int i = 1; i < n; ++i) {
        if (out[i] < out[i - 1]) {
            out[i] = out[i - 1];
        }
    }

    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prefix(const int *data, const unsigned char *mask, int *out, int n, int stride, int adjust)
{
    if (data == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int running = 0;
    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (mask != 0) {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t odd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vl);

            vint32m1_t half = __riscv_vdiv_vx_i32m1(v, 2, vl);
            vint32m1_t odd_delta = __riscv_vneg_v_i32m1(half, vl);
            vint32m1_t delta = __riscv_vmerge_vvm_i32m1(v, odd_delta, odd, vl);

            vuint8mf4_t mbytes = __riscv_vle8_v_u8mf4(mask + i, vl);
            vbool32_t mmask = __riscv_vmsne_vx_u8mf4_b32(mbytes, 0, vl);
            vint32m1_t plus = __riscv_vadd_vx_i32m1(v, adjust, vl);
            delta = __riscv_vmerge_vvm_i32m1(delta, plus, mmask, vl);

            vint32m1_t prefix = delta;
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, prefix, off, vl);
                prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vl);
            }
            prefix = __riscv_vadd_vx_i32m1(prefix, running, vl);
            __riscv_vse32_v_i32m1(out + i, prefix, vl);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(prefix, vl - 1, vl);
            running = (int)__riscv_vmv_x_s_i32m1_i32(vlast);

            i += (int)vl;
        }
    } else {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t odd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vl);

            vint32m1_t half = __riscv_vdiv_vx_i32m1(v, 2, vl);
            vint32m1_t odd_delta = __riscv_vneg_v_i32m1(half, vl);
            vint32m1_t prefix = __riscv_vmerge_vvm_i32m1(v, odd_delta, odd, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, prefix, off, vl);
                prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vl);
            }
            prefix = __riscv_vadd_vx_i32m1(prefix, running, vl);
            __riscv_vse32_v_i32m1(out + i, prefix, vl);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(prefix, vl - 1, vl);
            running = (int)__riscv_vmv_x_s_i32m1_i32(vlast);

            i += (int)vl;
        }
    }

    if (n > 1) {
        int carry = out[0];
        i = 1;
        const int int_min = (-2147483647 - 1);
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(out + i, vl);

            vint32m1_t prefix = v;
            vint32m1_t vmin = __riscv_vmv_v_x_i32m1(int_min, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vmin, prefix, off, vl);
                prefix = __riscv_vmax_vv_i32m1(prefix, shifted, vl);
            }
            prefix = __riscv_vmax_vx_i32m1(prefix, carry, vl);
            __riscv_vse32_v_i32m1(out + i, prefix, vl);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(prefix, vl - 1, vl);
            carry = (int)__riscv_vmv_x_s_i32m1_i32(vlast);

            i += (int)vl;
        }
    }

    return n;
}
