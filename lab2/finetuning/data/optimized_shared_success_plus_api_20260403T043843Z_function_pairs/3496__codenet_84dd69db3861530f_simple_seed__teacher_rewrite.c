/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3496
 * Dataset record id: teacher::codenet_84dd69db3861530f_simple_seed::grounded_direct_v1
 * sample_id: codenet_84dd69db3861530f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int column_match_score(const int *flag, const int *s, int R, int C) {
    int ans = 0;
    for (int i = 0; i < C; i++) {
        int same = 0;
        for (int j = 0; j < R; j++) {
            if (flag[j] == *(s + j * C + i)) {
                same++;
            }
        }
        ans += ((R - same) > same) ? (R - same) : same;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_match_score(const int *flag, const int *s, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int ans = 0;
    const ptrdiff_t stride_bytes = (ptrdiff_t)C * (ptrdiff_t)sizeof(int);

    const size_t vl = __riscv_vsetvl_e32m1((size_t)R);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
    const vuint32m1_t vone_u = __riscv_vmv_v_x_u32m1(1, vl);

    for (int i = 0; i < C; i++) {
        vuint32m1_t vacc = vzero_u;
        int j = 0;

        while (j < R) {
            const int rem = R - j;
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned int)rem, vl);

            const int *scol = s + (ptrdiff_t)j * (ptrdiff_t)C + i;
            const vint32m1_t vflag = __riscv_vle32_v_i32m1_m(m_active, flag + j, vl);
            const vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m_active, scol, stride_bytes, vl);

            const vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vflag, vs, vl);
            const vbool32_t m_match = __riscv_vmand_mm_b32(m_active, m_eq, vl);

            const vuint32m1_t vinc = __riscv_vmerge_vvm_u32m1(vzero_u, vone_u, m_match, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, vinc, vl);

            j += (int)vl;
        }

        const vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u, vl);
        const unsigned int same = __riscv_vmv_x_s_u32m1_u32(vsum);

        int diff = R - (int)same;
        ans += (diff > (int)same) ? diff : (int)same;
    }

    return ans;
}
