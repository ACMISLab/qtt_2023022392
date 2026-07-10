/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3370
 * Dataset record id: teacher::codenet_80607f64676e67af_simple_seed::grounded_direct_v1
 * sample_id: codenet_80607f64676e67af_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_fp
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
float check(const float a[100][3], int N, float x, float y){
    float minv = 3.402823466e38f;
    for(int i=0;i<N;i++){
        float dx = a[i][0] - x;
        dx = dx < 0.0f ? -dx : dx;
        float dy = a[i][1] - y;
        dy = dy < 0.0f ? -dy : dy;
        float v = a[i][2] + dx + dy;
        minv = v < minv ? v : minv;
    }
    int q = 0;
    for(int k=0;k<N;k++){
        float dx = a[k][0] - x;
        dx = dx < 0.0f ? -dx : dx;
        float dy = a[k][1] - y;
        dy = dy < 0.0f ? -dy : dy;
        float v = a[k][2] + dx + dy;
        float diff = v - minv;
        diff = diff < 0.0f ? -diff : diff;
        q += diff <= 1e-3f;
    }
    return (N > 0 ? minv : 0.0f) + (float)q * 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float check(const float a[100][3], int N, float x, float y)
{
    if (N <= 0) {
        return 0.0f;
    }

    const float fmax = 3.402823466e38f;
    const float negx = -x;
    const float negy = -y;
    const long stride = (long)sizeof(float) * 3L;

    size_t vl = __riscv_vsetvl_e32m1((size_t)N);
    int vstep = (int)vl;

    vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(fmax, vl);

    int i = 0;
    for (; i + vstep <= N; i += vstep) {
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(&a[i][0], stride, vl);
        vfloat32m1_t vy = __riscv_vlse32_v_f32m1(&a[i][1], stride, vl);
        vfloat32m1_t vz = __riscv_vlse32_v_f32m1(&a[i][2], stride, vl);

        vfloat32m1_t vdx = __riscv_vfadd_vf_f32m1(vx, negx, vl);
        vfloat32m1_t vdy = __riscv_vfadd_vf_f32m1(vy, negy, vl);
        vdx = __riscv_vfsgnjx_vv_f32m1(vdx, vdx, vl);
        vdy = __riscv_vfsgnjx_vv_f32m1(vdy, vdy, vl);

        vfloat32m1_t v = __riscv_vfadd_vv_f32m1(vz, vdx, vl);
        v = __riscv_vfadd_vv_f32m1(v, vdy, vl);
        vmin = __riscv_vfmin_vv_f32m1(vmin, v, vl);
    }

    vfloat32m1_t init_min = __riscv_vfmv_v_f_f32m1(fmax, vl);
    vfloat32m1_t red_min = __riscv_vfredmin_vs_f32m1_f32m1(vmin, init_min, vl);
    float minv = fmax;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_f32m1(&minv, red_min, vl1);

    for (; i < N; ++i) {
        float dx = a[i][0] - x;
        dx = dx < 0.0f ? -dx : dx;
        float dy = a[i][1] - y;
        dy = dy < 0.0f ? -dy : dy;
        float v = a[i][2] + dx + dy;
        minv = v < minv ? v : minv;
    }

    const float negmin = -minv;
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

    int q = 0;
    int k = 0;
    for (; k + vstep <= N; k += vstep) {
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(&a[k][0], stride, vl);
        vfloat32m1_t vy = __riscv_vlse32_v_f32m1(&a[k][1], stride, vl);
        vfloat32m1_t vz = __riscv_vlse32_v_f32m1(&a[k][2], stride, vl);

        vfloat32m1_t vdx = __riscv_vfadd_vf_f32m1(vx, negx, vl);
        vfloat32m1_t vdy = __riscv_vfadd_vf_f32m1(vy, negy, vl);
        vdx = __riscv_vfsgnjx_vv_f32m1(vdx, vdx, vl);
        vdy = __riscv_vfsgnjx_vv_f32m1(vdy, vdy, vl);

        vfloat32m1_t v = __riscv_vfadd_vv_f32m1(vz, vdx, vl);
        v = __riscv_vfadd_vv_f32m1(v, vdy, vl);

        vfloat32m1_t vdiff = __riscv_vfadd_vf_f32m1(v, negmin, vl);
        vdiff = __riscv_vfsgnjx_vv_f32m1(vdiff, vdiff, vl);

        vbool32_t m_le = __riscv_vmfle_vf_f32m1_b32(vdiff, 1e-3f, vl);
        vint32m1_t v_inc = __riscv_vmerge_vxm_i32m1(vcnt, 1, m_le, vl);
        v_inc = __riscv_vand_vx_i32m1(v_inc, 1, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, v_inc, vl);
    }

    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red_q = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vacc0, vl);
    int32_t qtmp = 0;
    __riscv_vse32_v_i32m1(&qtmp, red_q, vl1);
    q += (int)qtmp;

    for (; k < N; k++) {
        float dx = a[k][0] - x;
        dx = dx < 0.0f ? -dx : dx;
        float dy = a[k][1] - y;
        dy = dy < 0.0f ? -dy : dy;
        float v = a[k][2] + dx + dy;
        float diff = v - minv;
        diff = diff < 0.0f ? -diff : diff;
        q += (diff <= 1e-3f);
    }

    return minv + (float)q * 0.0f;
}
