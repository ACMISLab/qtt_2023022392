/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5088
 * Dataset record id: teacher::codenet_c7b8164d3b4f8c6f_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7b8164d3b4f8c6f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int cnt_simple(const int *sen, const int *f, int R, int C) {
    int res = 0;
    for (int j = 0; j < C; ++j) {
        int cc = 0;
        for (int i = 0; i < R; ++i) {
            if ((sen[i * C + j] != 0) == (f[i] != 0)) {
                ++cc;
            }
        }
        res += (cc > R - cc) ? cc : (R - cc);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cnt_simple(const int *sen, const int *f, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    const int32_t *sen32 = (const int32_t *)sen;
    const int32_t *f32 = (const int32_t *)f;
    const ptrdiff_t stride_bytes = (ptrdiff_t)C * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)R);

    int res = 0;
    for (int j = 0; j < C; ++j) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < R) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(R - i));
            const int32_t *sen_base = sen32 + (size_t)i * (size_t)C + (size_t)j;

            vint32m1_t vsen = __riscv_vlse32_v_i32m1(sen_base, stride_bytes, vl);
            vint32m1_t vf = __riscv_vle32_v_i32m1(f32 + i, vl);

            vbool32_t m_sen_nz = __riscv_vmsne_vx_i32m1_b32(vsen, 0, vl);
            vbool32_t m_f_nz = __riscv_vmsne_vx_i32m1_b32(vf, 0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsen_b = __riscv_vmerge_vxm_i32m1(vzero, 1, m_sen_nz, vl);
            vint32m1_t vf_b = __riscv_vmerge_vxm_i32m1(vzero, 1, m_f_nz, vl);

            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vsen_b, vf_b, vl);
            vint32m1_t vchunk = __riscv_vmerge_vxm_i32m1(vzero, 1, m_eq, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vchunk, vl);

            i += (int)vl;
        }

        {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t cc32 = 0;
            __riscv_vse32_v_i32m1(&cc32, vsum, 1);

            int cc = (int)cc32;
            int other = R - cc;
            res += (cc > other) ? cc : other;
        }
    }

    return res;
}
