/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5802
 * Dataset record id: teacher::codenet_f2028ae724306e1b_simple_seed::grounded_direct_v1
 * sample_id: codenet_f2028ae724306e1b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
_Bool divide_f32(float r, const float *restrict v, int n, int k) {
    int counter = 0;
    for (int i = 0; i < n; ++i) {
        float t = v[i] / r;
        int q = (int)t;
        q += (int)((t > 0.0f) && ((float)q < t)); /* ceil(t) without libm */
        counter += (q - 1);
    }
    return counter > k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool divide_f32(float r, const float *restrict v, int n, int k)
{
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vfloat32m1_t vv = __riscv_vle32_v_f32m1(v + i, vlmax);
        vfloat32m1_t vt = __riscv_vfdiv_vf_f32m1(vv, r, vlmax);

        vint32m1_t vq = __riscv_vfcvt_rtz_x_f_v_i32m1(vt, vlmax);
        vfloat32m1_t vqf = __riscv_vfcvt_f_x_v_f32m1(vq, vlmax);

        vbool32_t m_pos = __riscv_vmfgt_vf_f32m1_b32(vt, 0.0f, vlmax);
        vbool32_t m_lt = __riscv_vmflt_vv_f32m1_b32(vqf, vt, vlmax);
        vbool32_t m_inc = __riscv_vmand_mm_b32(m_pos, m_lt, vlmax);

        vint32m1_t vq_adj = __riscv_vadd_vx_i32m1_m(m_inc, vq, 1, vlmax);
        vint32m1_t vcontrib = __riscv_vadd_vx_i32m1(vq_adj, -1, vlmax);

        vint64m2_t vwide = __riscv_vwadd_vx_i64m2(vcontrib, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, vwide, vlmax);
    }

    int rem = n - i;
    if (rem > 0) {
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

        vfloat32m1_t vv = __riscv_vle32_v_f32m1_m(m, v + i, vlmax);
        vfloat32m1_t vt = __riscv_vfdiv_vf_f32m1(vv, r, vlmax);

        vint32m1_t vq = __riscv_vfcvt_rtz_x_f_v_i32m1(vt, vlmax);
        vfloat32m1_t vqf = __riscv_vfcvt_f_x_v_f32m1(vq, vlmax);

        vbool32_t m_pos = __riscv_vmfgt_vf_f32m1_b32(vt, 0.0f, vlmax);
        vbool32_t m_lt = __riscv_vmflt_vv_f32m1_b32(vqf, vt, vlmax);
        vbool32_t m_inc = __riscv_vmand_mm_b32(m_pos, m_lt, vlmax);

        vint32m1_t vq_adj = __riscv_vadd_vx_i32m1_m(m_inc, vq, 1, vlmax);
        vint32m1_t vcontrib = __riscv_vadd_vx_i32m1(vq_adj, -1, vlmax);

        vint64m2_t vwide = __riscv_vwadd_vx_i64m2(vcontrib, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vwide, vlmax);
    }

    vint64m1_t vs0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vs0, vlmax);
    long long counter = __riscv_vmv_x_s_i64m1_i64(vres);
    return counter > (long long)k;
}
