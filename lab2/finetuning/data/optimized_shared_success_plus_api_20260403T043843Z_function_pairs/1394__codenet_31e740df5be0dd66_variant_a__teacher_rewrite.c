/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1394
 * Dataset record id: teacher::codenet_31e740df5be0dd66_variant_a::grounded_direct_v1
 * sample_id: codenet_31e740df5be0dd66_variant_a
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
int selective_stride_reduce(const int *src, int n, int stride, int threshold, int *tag) {
    if (src == 0 || tag == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        tag[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        if (src[i] > threshold && tag[i] == 0) {
            for (int j = i; j < n; j += stride) {
                tag[j] += 1;
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        if (tag[i] == 0) {
            acc += src[i];
        } else if ((i % stride) == 0) {
            acc -= tag[i];
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_stride_reduce(const int *src, int n, int stride, int threshold, int *tag)
{
    if (src == 0 || tag == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(tag + i), vz, vl);
            i += (int)vl;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int r = 0; r < stride && r < n; ++r) {
        int i0 = r;
        while (i0 < n && src[i0] <= threshold) {
            i0 += stride;
        }
        if (i0 >= n) {
            continue;
        }

        int count = (n - i0 + stride - 1) / stride;
        int done = 0;
        while (done < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
            int *base = tag + i0 + done * stride;
            vint32m1_t vt = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            vt = __riscv_vadd_vx_i32m1(vt, 1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, vt, vl);
            done += (int)vl;
        }
    }

    size_t un = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(un);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    {
        size_t i = 0;
        while (i < un) {
            size_t vl = __riscv_vsetvl_e32m1(un - i);
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)(tag + i), vl);

            vbool32_t m_tag0 = __riscv_vmseq_vx_i32m1_b32(vt, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vs, m_tag0, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);
            i += vl;
        }
    }

    {
        size_t mcount = (un + (size_t)stride - 1) / (size_t)stride;
        size_t k = 0;
        while (k < mcount) {
            size_t vl = __riscv_vsetvl_e32m1(mcount - k);
            const int *base = tag + (ptrdiff_t)k * (ptrdiff_t)stride;
            vint32m1_t vt = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vneg_v_i32m1(vt, vl), vl);
            k += vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vsum, 1);
    return (int)out[0];
}
