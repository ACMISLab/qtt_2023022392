/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7064
 * Dataset record id: teacher::codenet_bf4492fd04f43f30_variant_a::grounded_direct_v1
 * sample_id: codenet_bf4492fd04f43f30_variant_a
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
int reduce_stride_delta(const int *signal, const int *reference, int length, int step, int penalty) {
    if (signal == 0 || reference == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    int blocks = length / step;
    int has_tail = (length % step) != 0;
    int total = 0;

    for (int i = 1; i < blocks; ++i) {
        int idx = i * step;
        int delta = *(signal + idx) - *(reference + idx);
        if (delta > 0) {
            total += delta * step;
        } else {
            total += delta - penalty;
        }
    }

    if (has_tail) {
        int idx = length - step;
        if (idx < 0) {
            idx = 0;
        }
        int delta = *(signal + idx) - *(reference + idx);
        if (delta > 0) {
            total += delta * step;
        } else {
            total += delta - penalty;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_delta(const int *signal, const int *reference, int length, int step, int penalty)
{
    if (signal == 0 || reference == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    int blocks = length / step;
    int has_tail = (length % step) != 0;
    int total = 0;

    int count = blocks - 1;
    if (count > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        const int *sig_ptr = signal + step;
        const int *ref_ptr = reference + step;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int processed = 0;
        while (count - processed >= (int)vlmax) {
            vint32m1_t vs = __riscv_vlse32_v_i32m1(sig_ptr, byte_stride, vlmax);
            vint32m1_t vr = __riscv_vlse32_v_i32m1(ref_ptr, byte_stride, vlmax);
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vs, vr, vlmax);

            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vlmax);
            vint32m1_t vneg = __riscv_vsub_vx_i32m1(vdelta, penalty, vlmax);
            vint32m1_t vpos = __riscv_vmul_vx_i32m1(vdelta, step, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vpos, vneg, vlmax);
            vint32m1_t vcontrib = __riscv_vadd_vv_i32m1_m(mpos, vneg, vdiff, vlmax);

            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);

            sig_ptr += (ptrdiff_t)vlmax * (ptrdiff_t)step;
            ref_ptr += (ptrdiff_t)vlmax * (ptrdiff_t)step;
            processed += (int)vlmax;
        }

        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int tmp[1];
        __riscv_vse32_v_i32m1(tmp, vred, vl1);
        total += tmp[0];

        for (; processed < count; ++processed) {
            int delta = *sig_ptr - *ref_ptr;
            if (delta > 0) {
                total += delta * step;
            } else {
                total += delta - penalty;
            }
            sig_ptr += step;
            ref_ptr += step;
        }
    }

    if (has_tail) {
        int idx = length - step;
        if (idx < 0) {
            idx = 0;
        }
        int delta = *(signal + idx) - *(reference + idx);
        if (delta > 0) {
            total += delta * step;
        } else {
            total += delta - penalty;
        }
    }

    return total;
}
