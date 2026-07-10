/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7136
 * Dataset record id: teacher::codenet_e195a436839b73bf_variant_a::grounded_direct_v1
 * sample_id: codenet_e195a436839b73bf_variant_a
 * split: val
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
int accumulate_flagged_stride(const int *data, const int *values, int n, int stride, int *prefix_out, int out_cap) {
    if (data == 0 || values == 0 || prefix_out == 0 || n <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    int written = 0;
    int reduced = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        if (data[idx] == 1) {
            reduced += values[idx];
            if (written < out_cap) {
                prefix_out[written] = reduced;
                ++written;
            }
        } else if (reduced > 0) {
            reduced -= 1;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_flagged_stride(const int *data, const int *values, int n, int stride, int *prefix_out, int out_cap)
{
    if (data == 0 || values == 0 || prefix_out == 0 || n <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int written = 0;
    int reduced = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *data_base = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *vals_base = (const int32_t *)(values + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t vflag = __riscv_vlse32_v_i32m1(data_base, byte_stride, vl);
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(vals_base, byte_stride, vl);

        size_t vl_sub = vl;
        while (vl_sub) {
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vflag, 1, vl_sub);
            long first = __riscv_vfirst_m_b32(m1, vl_sub);
            if (first < 0) {
                int dec = (int)vl_sub;
                reduced = (reduced > dec) ? (reduced - dec) : 0;
                break;
            }

            if (first) {
                int dec = (int)first;
                reduced = (reduced > dec) ? (reduced - dec) : 0;

                vflag = __riscv_vslidedown_vx_i32m1(vflag, (size_t)first, vl_sub);
                vvals = __riscv_vslidedown_vx_i32m1(vvals, (size_t)first, vl_sub);
                vl_sub -= (size_t)first;
            }

            reduced += (int)__riscv_vmv_x_s_i32m1_i32(vvals);
            if (written < out_cap) {
                prefix_out[written++] = reduced;
            }

            vflag = __riscv_vslidedown_vx_i32m1(vflag, 1, vl_sub);
            vvals = __riscv_vslidedown_vx_i32m1(vvals, 1, vl_sub);
            vl_sub -= 1;
        }

        i += (int)vl;
    }

    return written;
}
