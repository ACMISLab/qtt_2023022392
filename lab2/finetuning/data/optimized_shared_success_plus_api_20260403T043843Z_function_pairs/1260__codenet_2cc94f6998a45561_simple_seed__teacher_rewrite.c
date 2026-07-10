/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1260
 * Dataset record id: teacher::codenet_2cc94f6998a45561_simple_seed::grounded_direct_v1
 * sample_id: codenet_2cc94f6998a45561_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
float f(int n, const float *x, float *y, float a){
    float sum = 0.0f;
    for(int i = 0; i < n; ++i){
        float v = x[i];
        float r = v * a + (float)i * 0.001f;
        y[i] = r;
        sum += r;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float f(int n, const float *x, float *y, float a)
{
    if (n <= 0) {
        return 0.0f;
    }

    if (x != y) {
        const uintptr_t x0 = (uintptr_t)(const void *)x;
        const uintptr_t y0 = (uintptr_t)(const void *)y;
        const uintptr_t bytes = (uintptr_t)(size_t)n * (uintptr_t)sizeof(float);
        const uintptr_t x1 = x0 + bytes;
        const uintptr_t y1 = y0 + bytes;
        if (x0 < y1 && y0 < x1) {
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                float v = x[i];
                float r = v * a + (float)i * 0.001f;
                y[i] = r;
                sum += r;
            }
            return sum;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    vfloat32m1_t vsum = vzero;

    for (int i = 0; i < n; i += (int)vlmax) {
        const int rem = n - i;
        const float *xp = x + i;
        float *yp = y + i;

        if (rem >= (int)vlmax) {
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1(xp, vlmax);
            const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
            const vfloat32m1_t vfidx = __riscv_vfcvt_f_xu_v_f32m1(vidx, vlmax);
            const vfloat32m1_t voff = __riscv_vfmul_vf_f32m1(vfidx, 0.001f, vlmax);
            const vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(voff, a, vx, vlmax);
            __riscv_vse32_v_f32m1(yp, vout, vlmax);
            vsum = __riscv_vfadd_vv_f32m1(vsum, vout, vlmax);
        } else {
            const vbool32_t m0 = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            const vfloat32m1_t vx = __riscv_vle32_v_f32m1_m(m0, xp, vlmax);
            const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
            const vfloat32m1_t vfidx = __riscv_vfcvt_f_xu_v_f32m1(vidx, vlmax);
            const vfloat32m1_t voff = __riscv_vfmul_vf_f32m1(vfidx, 0.001f, vlmax);
            const vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(voff, a, vx, vlmax);
            __riscv_vse32_v_f32m1_m(m0, yp, vout, vlmax);
            vsum = __riscv_vfadd_vv_f32m1_m(m0, vsum, vout, vlmax);
        }
    }

    const vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    float sum = 0.0f;
    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_f32m1(&sum, vred, vl1);
    return sum;
}
