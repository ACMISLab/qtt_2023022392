/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6030
 * Dataset record id: teacher::codenet_339148044b33b83b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_339148044b33b83b_simple_seed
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
void buble(int *restrict a, int l) {
    for (int i = 0; i < l; ++i) {
        for (int j = i; j < l; ++j) {
            int ai = a[i];
            int aj = a[j];
            int swap = ai < aj;
            a[i] = swap ? aj : ai;
            a[j] = swap ? ai : aj;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void buble(int *restrict a, int l)
{
    if (l <= 1) {
        return;
    }

    for (int i = 0; i < l - 1; i++) {
        const int remaining = l - i;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);

        size_t vl = vlmax;
        vint32m1_t vmax = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        int j = i + (int)vl;
        while (j < l) {
            vl = __riscv_vsetvl_e32m1((size_t)(l - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + j), vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
            j += (int)vl;
        }

        int max_val = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax, vmax, vlmax));

        int max_idx = i;
        j = i;
        while (j < l) {
            vl = __riscv_vsetvl_e32m1((size_t)(l - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + j), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, max_val, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                max_idx = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        int ai = a[i];
        int aj = a[max_idx];
        a[i] = aj;
        a[max_idx] = ai;
    }
}
