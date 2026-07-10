/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5755
 * Dataset record id: teacher::codenet_ed035b72513ab922_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed035b72513ab922_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int has_target_card(int h, const int *restrict df_values, int m, const int *restrict tc, int n) {
    int found = 0;
    for (int i = 0; i < m && !found; ++i) {
        int t = h + df_values[i] / 2;
        int active = (t >= 0 && t <= 100);
        for (int j = 0; j < n && active && !found; ++j) {
            int v = tc[j];
            int eq = (t == v);
            found |= eq;
            active = active && (t > v);
        }
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_target_card(int h, const int *restrict df_values, int m, const int *restrict tc, int n)
{
    int found = 0;

    for (int i = 0; i < m && !found; ++i) {
        int t = h + df_values[i] / 2;
        if (t < 0 || t > 100) continue;

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vtc = __riscv_vle32_v_i32m1((const int32_t *)(tc + j), vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vtc, (int32_t)t, vl);
            long idx = __riscv_vfirst_m_b32(m_ge, vl);
            if (idx >= 0) {
                found = (tc[j + (int)idx] == t);
                break;
            }
            j += (int)vl;
        }
    }

    return found;
}
