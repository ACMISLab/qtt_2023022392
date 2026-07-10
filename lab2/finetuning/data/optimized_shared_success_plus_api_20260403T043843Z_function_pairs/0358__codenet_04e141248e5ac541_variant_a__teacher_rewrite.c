/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0358
 * Dataset record id: teacher::codenet_04e141248e5ac541_variant_a::grounded_direct_v1
 * sample_id: codenet_04e141248e5ac541_variant_a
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
int reverse_stride_conditional_scan(const int *src, int n, int stride, int pivot, int *dst) {
    int write_idx = 0;
    int running = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = n - 1; i >= 0; i -= stride) {
        int v = src[i];
        if (v >= pivot) {
            running += v;
        } else {
            running -= v;
        }
        dst[write_idx++] = running;
    }

    return write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_conditional_scan(const int *src, int n, int stride, int pivot, int *dst)
{
    int write_idx = 0;
    int running = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));

    const int32_t *base = (const int32_t *)(src + (n - 1));
    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(vs, (int32_t)pivot, vl);
        vint32m1_t neg = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t terms = __riscv_vmerge_vvm_i32m1(neg, vs, ge, vl);

        vint32m1_t scan = terms;
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(zero, scan, offset, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        vint32m1_t out = __riscv_vadd_vx_i32m1(scan, running, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + write_idx), out, vl);

        running = (int)__riscv_vmv_x_s_i32m1_i32(
            __riscv_vslidedown_vx_i32m1(out, (size_t)(vl - 1), vl));

        write_idx += (int)vl;
        i += (int)vl;
        base -= (ptrdiff_t)stride * (ptrdiff_t)vl;
    }

    return write_idx;
}
