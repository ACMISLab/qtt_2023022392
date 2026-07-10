/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7168
 * Dataset record id: teacher::codenet_ffdee441084e13e1_variant_a::grounded_direct_v1
 * sample_id: codenet_ffdee441084e13e1_variant_a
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
int stride_filter_reduce(const int *src, int length, int stride, int *flags) {
    if (src == 0 || flags == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int sum = 0;
    for (int i = 0; i < length; ++i) {
        int v = *(src + i * stride);

        if (i < 2 || i >= length - 3) {
            flags[i] = 0;
            continue;
        }

        if ((v & 1) != 0) {
            flags[i] = 1;
            sum += v;
        } else {
            flags[i] = 0;
            sum -= v / 2;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_reduce(const int *src, int length, int stride, int *flags)
{
    if (src == 0 || flags == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int sum = 0;

    if (length <= 2) {
        for (int i = 0; i < length; ++i) {
            flags[i] = 0;
        }
        return 0;
    }

    int interior_start = 2;
    int interior_end = length - 3;
    if (interior_end <= interior_start) {
        for (int i = 0; i < length; ++i) {
            flags[i] = 0;
        }
        return 0;
    }

    flags[0] = 0;
    flags[1] = 0;
    flags[length - 1] = 0;
    flags[length - 2] = 0;
    flags[length - 3] = 0;

    const int32_t *sp = (const int32_t *)(src + (ptrdiff_t)interior_start * (ptrdiff_t)stride);
    int32_t *fp = (int32_t *)(flags + interior_start);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int n = interior_end - interior_start;
    while (n >= (int)vlmax) {
        vint32m1_t v = (stride == 1) ? __riscv_vle32_v_i32m1(sp, vlmax)
                                     : __riscv_vlse32_v_i32m1(sp, byte_stride, vlmax);

        vint32m1_t vflag = __riscv_vand_vx_i32m1(v, 1, vlmax);
        __riscv_vse32_v_i32m1(fp, vflag, vlmax);

        vbool32_t modd = __riscv_vmseq_vx_i32m1_b32(vflag, 1, vlmax);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(v, 1, vlmax);
        vint32m1_t veven = __riscv_vsub_vv_i32m1(vzero, vhalf, vlmax);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(veven, v, modd, vlmax);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);

        fp += (ptrdiff_t)vlmax;
        if (stride == 1) {
            sp += (ptrdiff_t)vlmax;
        } else {
            sp = (const int32_t *)((const char *)sp + (ptrdiff_t)vlmax * byte_stride);
        }
        n -= (int)vlmax;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    sum = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (int i = 0; i < n; ++i) {
        int v = *(const int *)sp;
        if ((v & 1) != 0) {
            fp[i] = 1;
            sum += v;
        } else {
            fp[i] = 0;
            sum -= v / 2;
        }
        sp = (stride == 1) ? (sp + 1) : (const int32_t *)((const char *)sp + byte_stride);
    }

    return sum;
}
