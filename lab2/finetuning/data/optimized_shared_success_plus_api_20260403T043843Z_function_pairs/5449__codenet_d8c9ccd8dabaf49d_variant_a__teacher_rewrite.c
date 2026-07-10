/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5449
 * Dataset record id: teacher::codenet_d8c9ccd8dabaf49d_variant_a::grounded_direct_v1
 * sample_id: codenet_d8c9ccd8dabaf49d_variant_a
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
int apply_stride_power_clip(const int *input, int *output, int count, int stride, int power, int clip_value) {
    if (!input || !output || count <= 0 || stride <= 0 || power < 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < count; ++i) {
        const int *cell = input + i * stride;
        int base = *cell;
        int v = 1;

        for (int e = 0; e < power; ++e) {
            v *= base;
        }

        if (v > clip_value) {
            output[i] = clip_value;
        } else if (v < -clip_value) {
            output[i] = -clip_value;
        } else {
            output[i] = v;
        }

        total += output[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_stride_power_clip(const int *input, int *output, int count, int stride, int power, int clip_value)
{
    if (!input || !output || count <= 0 || stride <= 0 || power < 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int32_t *src = (const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vbase = __riscv_vlse32_v_i32m1(src, byte_stride, vl);

        vint32m1_t vpow = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vcur = vbase;
        for (int exp = power; exp > 0; exp >>= 1) {
            if (exp & 1) {
                vpow = __riscv_vmul_vv_i32m1(vpow, vcur, vl);
            }
            vcur = __riscv_vmul_vv_i32m1(vcur, vcur, vl);
        }

        int32_t neg_clip = -clip_value;
        vbool32_t mlo = __riscv_vmslt_vx_i32m1_b32(vpow, neg_clip, vl);
        vbool32_t mhi = __riscv_vmsgt_vx_i32m1_b32(vpow, clip_value, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vpow, neg_clip, mlo, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, clip_value, mhi, vl);

        __riscv_vse32_v_i32m1((int32_t *)(output + i), vout, vl);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vout, vl);
        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlred);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlred);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
