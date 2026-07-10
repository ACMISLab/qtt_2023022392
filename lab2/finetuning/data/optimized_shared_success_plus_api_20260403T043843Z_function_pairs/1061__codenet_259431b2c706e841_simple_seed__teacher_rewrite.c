/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1061
 * Dataset record id: teacher::codenet_259431b2c706e841_simple_seed::grounded_direct_v1
 * sample_id: codenet_259431b2c706e841_simple_seed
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
int nextMin(int curr, const float *restrict arr, const unsigned char *restrict used, int n) {
    int indx = -1;
    float Min = 1e9f;
    const float *restrict row = arr + (long)curr * (long)n;

    for (int i = 0; i < n; ++i) {
        float w = row[i];
        if (w != -1.0f && used[i] == 0 && w <= Min) {
            Min = w;
            indx = i;
        }
    }

    if (indx == -1) {
        for (int i = 0; i < n; ++i) {
            if (used[i] == 0) {
                indx = i;
                break;
            }
        }
    }

    return indx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int nextMin(int curr, const float *restrict arr, const unsigned char *restrict used, int n)
{
    int indx = -1;
    const float Min = 1e9f;
    const float *restrict row = arr + (long)curr * (long)n;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(Min, vlmax);
    vint32m1_t vidx_best = __riscv_vmv_v_x_i32m1(-1, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vw = __riscv_vle32_v_f32m1(row + i, vl);
        vuint32m1_t vw_bits = __riscv_vreinterpret_v_f32m1_u32m1(vw);

        vbool32_t m_w_ok = __riscv_vmsne_vx_u32m1_b32(vw_bits, 0xbf800000u, vl);
        vuint8mf4_t vused = __riscv_vle8_v_u8mf4(used + i, vl);
        vbool32_t m_unused = __riscv_vmseq_vx_u8mf4_b32(vused, 0, vl);
        vbool32_t m_valid = __riscv_vmand_mm_b32(m_w_ok, m_unused, vl);

        vbool32_t m_le = __riscv_vmfle_vv_f32m1_b32(vw, vmin, vl);
        vbool32_t m_upd = __riscv_vmand_mm_b32(m_valid, m_le, vl);

        vmin = __riscv_vmerge_vvm_f32m1(vmin, vw, m_upd, vl);

        vuint32m1_t voffs = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vid_u = __riscv_vadd_vx_u32m1(voffs, (unsigned int)i, vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vidx_best = __riscv_vmerge_vvm_i32m1(vidx_best, vid, m_upd, vl);

        i += (int)vl;
    }

    vbool32_t m_found = __riscv_vmsne_vx_i32m1_b32(vidx_best, -1, vlmax);
    if (__riscv_vcpop_m_b32(m_found, vlmax) != 0) {
        vfloat32m1_t vred = __riscv_vfredmin_vs_f32m1_f32m1(vmin, __riscv_vfmv_v_f_f32m1(Min, vlmax), vlmax);
        float minv = __riscv_vfmv_f_s_f32m1_f32(vred);

        vbool32_t m_le_min = __riscv_vmfle_vf_f32m1_b32(vmin, minv, vlmax);
        vfloat32m1_t vneg = __riscv_vfsub_vv_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vlmax), vmin, vlmax);
        vbool32_t m_ge_min = __riscv_vmfle_vf_f32m1_b32(vneg, -minv, vlmax);
        vbool32_t m_eq_min = __riscv_vmand_mm_b32(m_le_min, m_ge_min, vlmax);
        m_eq_min = __riscv_vmand_mm_b32(m_eq_min, m_found, vlmax);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);
        vint32m1_t vidx_sel = __riscv_vmerge_vvm_i32m1(vneg1, vidx_best, m_eq_min, vlmax);
        vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vidx_sel, vneg1, vlmax);
        indx = __riscv_vmv_x_s_i32m1_i32(vmax);
    }

    if (indx == -1) {
        for (int i = 0; i < n; ++i) {
            if (used[i] == 0) {
                indx = i;
                break;
            }
        }
    }

    return indx;
}
