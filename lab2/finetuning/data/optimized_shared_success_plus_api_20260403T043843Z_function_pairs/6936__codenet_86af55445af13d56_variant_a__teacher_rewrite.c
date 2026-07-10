/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6936
 * Dataset record id: teacher::codenet_86af55445af13d56_variant_a::grounded_direct_v1
 * sample_id: codenet_86af55445af13d56_variant_a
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
int rebuild_and_reduce_strided(const int *src, int *data, int *mod, int n, int stride, int clamp) {
    int sum = 0;
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        data[i] = 0;
        mod[i] = 0;
    }

    for (int pos = 0; pos < n; pos += stride) {
        int v = src[pos];
        if (v > clamp) {
            data[pos] = clamp;
            mod[pos] = 1;
        } else if (v < -clamp) {
            data[pos] = -clamp;
            mod[pos] = -1;
        } else {
            data[pos] = v;
        }
        sum += data[pos];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebuild_and_reduce_strided(const int *src, int *data, int *mod, int n, int stride, int clamp)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax32);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(data + i, vz, vl);
        __riscv_vse32_v_i32m1(mod + i, vz, vl);
        i += (int)vl;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int low = -clamp;

    vint32m1_t vacc = vzero32;

    int i = 0;
    for (; i + (int)vlmax32 <= count; i += (int)vlmax32) {
        const int *src_base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        int *data_base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        int *mod_base = mod + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vs = __riscv_vlse32_v_i32m1(src_base, byte_stride, vlmax32);

        vbool32_t vgt = __riscv_vmsgt_vx_i32m1_b32(vs, clamp, vlmax32);
        vbool32_t vlt = __riscv_vmslt_vx_i32m1_b32(vs, low, vlmax32);

        vint32m1_t vout = vs;
        vout = __riscv_vmerge_vxm_i32m1(vout, low, vlt, vlmax32);
        vout = __riscv_vmerge_vxm_i32m1(vout, clamp, vgt, vlmax32);

        vint32m1_t vmod = vzero32;
        vmod = __riscv_vmerge_vxm_i32m1(vmod, -1, vlt, vlmax32);
        vmod = __riscv_vmerge_vxm_i32m1(vmod, 1, vgt, vlmax32);

        __riscv_vsse32_v_i32m1(data_base, byte_stride, vout, vlmax32);
        __riscv_vsse32_v_i32m1(mod_base, byte_stride, vmod, vlmax32);

        vacc = __riscv_vadd_vv_i32m1(vacc, vout, vlmax32);
    }

    int tail_sum = 0;
    for (; i < count; ++i) {
        int pos = i * stride;
        int v = src[pos];
        if (v > clamp) {
            v = clamp;
            mod[pos] = 1;
        } else if (v < low) {
            v = low;
            mod[pos] = -1;
        } else {
            mod[pos] = 0;
        }
        data[pos] = v;
        tail_sum += v;
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vlmax32);
    return __riscv_vmv_x_s_i32m1_i32(vres) + tail_sum;
}
