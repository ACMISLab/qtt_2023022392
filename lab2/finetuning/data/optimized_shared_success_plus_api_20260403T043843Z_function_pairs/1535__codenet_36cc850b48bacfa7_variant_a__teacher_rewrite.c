/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1535
 * Dataset record id: teacher::codenet_36cc850b48bacfa7_variant_a::grounded_direct_v1
 * sample_id: codenet_36cc850b48bacfa7_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int stride_clamp_and_reduce(int *data, int n, int stride, int bias, int limit)
{
    if (data == 0 || n <= 0 || stride <= 0 || limit < 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        int left = (i - stride >= 0) ? data[i - stride] : data[i];
        int right = (i + stride < n) ? data[i + stride] : data[i];
        int updated = data[i] + ((left + right) / 2) - bias;

        if (updated > limit) {
            data[i] = limit;
        } else if (updated < -limit) {
            data[i] = -limit;
        } else {
            data[i] = updated;
        }

        total += data[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_clamp_and_reduce(int *data, int n, int stride, int bias, int limit)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (data == 0 || n <= 0 || stride <= 0 || limit < 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    if (count <= 0) {
        return 0;
    }

    int last_j = count - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const int32_t lim = (int32_t)limit;
    const int32_t nlim = (int32_t)(-lim);

    if (last_j == 0) {
        int32_t v0 = (int32_t)data[0];
        int32_t updated = v0 + ((v0 + v0) / 2) - (int32_t)bias;
        if (updated > lim) {
            updated = lim;
        } else if (updated < nlim) {
            updated = nlim;
        }
        data[0] = (int)updated;
        return (int)updated;
    }

    int32_t prev_updated = 0;
    size_t vlacc = __riscv_vsetvl_e32m1((size_t)32);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlacc);
    vint32m1_t vzero = vacc;

    for (int j = 0; j < last_j; ) {
        size_t avl = (size_t)(last_j - j);
        if (avl > vlacc) {
            avl = vlacc;
        }
        size_t vl = __riscv_vsetvl_e32m1(avl);

        const int32_t *base_c = (const int32_t *)(data + (ptrdiff_t)j * (ptrdiff_t)stride);
        const int32_t *base_r = (const int32_t *)(data + (ptrdiff_t)(j + 1) * (ptrdiff_t)stride);

        vint32m1_t vc = __riscv_vlse32_v_i32m1(base_c, byte_stride, vl);
        vint32m1_t vr = __riscv_vlse32_v_i32m1(base_r, byte_stride, vl);

        int32_t prev = (j == 0) ? (int32_t)data[0] : prev_updated;
        vint32m1_t y = vc;
        for (size_t iter = 0; iter < vl; ++iter) {
            vint32m1_t left = __riscv_vslide1up_vx_i32m1(y, prev, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(left, vr, vl);

            vint32m1_t half = __riscv_vsra_vx_i32m1(sum, 1, vl);
            vint32m1_t sum_lsb = __riscv_vand_vx_i32m1(sum, 1, vl);
            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(sum, 0, vl);
            vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(sum_lsb, 0, vl);
            vbool32_t negodd = __riscv_vmand_mm_b32(neg, odd, vl);
            vint32m1_t half_p1 = __riscv_vadd_vx_i32m1(half, 1, vl);
            half = __riscv_vmerge_vvm_i32m1(half, half_p1, negodd, vl);

            y = __riscv_vadd_vv_i32m1(vc, half, vl);
            y = __riscv_vsub_vx_i32m1(y, (int32_t)bias, vl);
            y = __riscv_vmax_vx_i32m1(y, nlim, vl);
            y = __riscv_vmin_vx_i32m1(y, lim, vl);
        }

        __riscv_vsse32_v_i32m1((int32_t *)base_c, byte_stride, y, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, y, vl);

        prev_updated = (int32_t)data[(j + (int)vl - 1) * stride];
        j += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlacc);
    int32_t total32;
    __riscv_vse32_v_i32m1(&total32, red, 1);
    int total = (int)total32;

    {
        int idx = last_j * stride;
        int32_t center = (int32_t)data[idx];
        int32_t left = prev_updated;
        int32_t right = center;

        int32_t updated = center + ((left + right) / 2) - (int32_t)bias;

        if (updated > lim) {
            updated = lim;
        } else if (updated < nlim) {
            updated = nlim;
        }

        data[idx] = (int)updated;
        total += (int)updated;
    }

    return total;
}
