/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5418
 * Dataset record id: teacher::codenet_d7b4dfbd3696d4c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_d7b4dfbd3696d4c1_simple_seed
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
float simple_seed(const float *x, float *y, int n, float scale, float bias)
{
    int i = 0;
    float acc = 0.0f;
    while (i < n) {
        float v = x[i];
        float w = v * scale + bias;
        float z = (w > 0.0f) ? w : 0.0f;
        y[i] = z;
        acc += z;
        i++;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed(const float *x, float *y, int n, float scale, float bias)
{
    if (n <= 0) {
        return 0.0f;
    }

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_u);

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vacc = vzero;

    size_t i = 0;
    for (; i + vlmax <= n_u; i += vlmax) {
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vlmax);
        vfloat32m1_t vw = __riscv_vfmul_vf_f32m1(vx, scale, vlmax);
        vw = __riscv_vfadd_vf_f32m1(vw, bias, vlmax);
        vfloat32m1_t vz = __riscv_vfmax_vf_f32m1(vw, 0.0f, vlmax);
        __riscv_vse32_v_f32m1(y + i, vz, vlmax);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vz, vlmax);
    }

    if (i < n_u) {
        const size_t tail = n_u - i;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)tail, vlmax);

        vfloat32m1_t vx = __riscv_vle32_v_f32m1_m(mask, x + i, vlmax);
        vfloat32m1_t vw = __riscv_vfmul_vf_f32m1(vx, scale, vlmax);
        vw = __riscv_vfadd_vf_f32m1(vw, bias, vlmax);
        vfloat32m1_t vz = __riscv_vfmax_vf_f32m1(vw, 0.0f, vlmax);

        __riscv_vse32_v_f32m1_m(mask, y + i, vz, vlmax);
        vacc = __riscv_vfadd_vv_f32m1_m(mask, vacc, vz, vlmax);
    }

    vfloat32m1_t vs = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}
