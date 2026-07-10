/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5819
 * Dataset record id: teacher::codenet_f3a5fb7fb343f16b_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3a5fb7fb343f16b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
float accumulate_and_clear_tile(int n, float tile[restrict static 4][n], const unsigned char *restrict skip) {
    float re = 0.0f;
    for (int i = 0; i < n; ++i) {
        const int active = (skip[i] == 0);
        const float v0 = tile[0][i];
        const float v1 = tile[1][i];
        const float v2 = tile[2][i];
        const float v3 = tile[3][i];
        re += active ? (v0 + v1 + v2 + v3) : 0.0f;
        tile[0][i] = active ? 0.0f : v0;
        tile[1][i] = active ? 0.0f : v1;
        tile[2][i] = active ? 0.0f : v2;
        tile[3][i] = active ? 0.0f : v3;
    }
    return re;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float accumulate_and_clear_tile(int n, float tile[restrict static 4][n], const unsigned char *restrict skip)
{
    if (n <= 0) {
        return 0.0f;
    }

    float *row0 = tile[0];
    float *row1 = tile[1];
    float *row2 = tile[2];
    float *row3 = tile[3];

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_u);

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vacc = vzero;

    size_t i = 0;
    for (; i + vlmax <= n_u; i += vlmax) {
        vuint8mf4_t vsk = __riscv_vle8_v_u8mf4(skip + i, vlmax);
        vbool32_t m_active = __riscv_vmseq_vx_u8mf4_b32(vsk, (uint8_t)0, vlmax);

        vfloat32m1_t v0 = __riscv_vle32_v_f32m1(row0 + i, vlmax);
        vfloat32m1_t v1 = __riscv_vle32_v_f32m1(row1 + i, vlmax);
        vfloat32m1_t v2 = __riscv_vle32_v_f32m1(row2 + i, vlmax);
        vfloat32m1_t v3 = __riscv_vle32_v_f32m1(row3 + i, vlmax);

        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(v0, v1, vlmax);
        sum = __riscv_vfadd_vv_f32m1(sum, v2, vlmax);
        sum = __riscv_vfadd_vv_f32m1(sum, v3, vlmax);

        vacc = __riscv_vfadd_vv_f32m1_m(m_active, vacc, sum, vlmax);

        __riscv_vse32_v_f32m1_m(m_active, row0 + i, vzero, vlmax);
        __riscv_vse32_v_f32m1_m(m_active, row1 + i, vzero, vlmax);
        __riscv_vse32_v_f32m1_m(m_active, row2 + i, vzero, vlmax);
        __riscv_vse32_v_f32m1_m(m_active, row3 + i, vzero, vlmax);
    }

    if (i < n_u) {
        const size_t tail = n_u - i;
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)tail, vlmax);

        const vuint8mf4_t vsk = __riscv_vle8_v_u8mf4_m(m_tail, skip + i, vlmax);
        const vbool32_t m_active = __riscv_vmseq_vx_u8mf4_b32(vsk, (uint8_t)0, vlmax);
        const vbool32_t m = __riscv_vmand_mm_b32(m_tail, m_active, vlmax);

        const vfloat32m1_t v0 = __riscv_vle32_v_f32m1_m(m_tail, row0 + i, vlmax);
        const vfloat32m1_t v1 = __riscv_vle32_v_f32m1_m(m_tail, row1 + i, vlmax);
        const vfloat32m1_t v2 = __riscv_vle32_v_f32m1_m(m_tail, row2 + i, vlmax);
        const vfloat32m1_t v3 = __riscv_vle32_v_f32m1_m(m_tail, row3 + i, vlmax);

        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(v0, v1, vlmax);
        sum = __riscv_vfadd_vv_f32m1(sum, v2, vlmax);
        sum = __riscv_vfadd_vv_f32m1(sum, v3, vlmax);

        vacc = __riscv_vfadd_vv_f32m1_m(m, vacc, sum, vlmax);

        __riscv_vse32_v_f32m1_m(m, row0 + i, vzero, vlmax);
        __riscv_vse32_v_f32m1_m(m, row1 + i, vzero, vlmax);
        __riscv_vse32_v_f32m1_m(m, row2 + i, vzero, vlmax);
        __riscv_vse32_v_f32m1_m(m, row3 + i, vzero, vlmax);
    }

    const vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}
