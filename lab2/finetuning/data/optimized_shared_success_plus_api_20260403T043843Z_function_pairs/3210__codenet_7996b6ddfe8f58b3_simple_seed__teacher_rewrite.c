/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3210
 * Dataset record id: teacher::codenet_7996b6ddfe8f58b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_7996b6ddfe8f58b3_simple_seed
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
void clear_triplet_and_score(int n, int s[restrict static 5][n], int i, int j, int *restrict point)
{
    if (i < 0 || i >= n || j < 0 || j + 2 >= 5 || point == 0) {
        return;
    }

    if (s[j][i] == s[j + 1][i] && s[j + 1][i] == s[j + 2][i]) {
        int p = s[j][i];
        int active = 1;
        for (int k = j; k < 5; ++k) {
            int same = active && (s[k][i] == p);
            *point += same ? p : 0;
            s[k][i] = same ? 0 : s[k][i];
            active = same;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_triplet_and_score(int n, int s[restrict static 5][n], int i, int j, int *restrict point)
{
    if (i < 0 || i >= n || j < 0 || j + 2 >= 5 || point == 0) {
        return;
    }

    int a0 = s[j][i];
    int a1 = s[j + 1][i];
    int a2 = s[j + 2][i];
    if (a0 == a1 && a1 == a2) {
        int p = a0;
        int len = 5 - j;
        size_t vl = __riscv_vsetvl_e32m1((size_t)len);
        const ptrdiff_t stride_bytes = (ptrdiff_t)n * (ptrdiff_t)sizeof(int32_t);

        int32_t *base = (int32_t *)&s[j][i];
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

        vbool32_t m_bad = __riscv_vmsne_vx_i32m1_b32(v, p, vl);
        long first_bad = __riscv_vfirst_m_b32(m_bad, vl);
        int prefix = (first_bad < 0) ? (int)vl : (int)first_bad;

        if (prefix > 0) {
            *point += p * prefix;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m_prefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)prefix, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1_m(m_prefix, base, stride_bytes, vzero, vl);
        }
    }
}
