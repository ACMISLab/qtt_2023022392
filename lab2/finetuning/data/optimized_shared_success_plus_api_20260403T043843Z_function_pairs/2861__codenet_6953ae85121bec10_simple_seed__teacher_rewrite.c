/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2861
 * Dataset record id: teacher::codenet_6953ae85121bec10_simple_seed::grounded_direct_v1
 * sample_id: codenet_6953ae85121bec10_simple_seed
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
_Bool is_win(int i, const int *restrict player, int n) {
    int ok = 1;
    for (int nth = 0; nth < n; ++nth) {
        int check = (nth != i);
        int zero = (player[nth] == 0);
        ok &= (!check) | zero;
    }
    return (_Bool)ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool is_win(int i, const int *restrict player, int n)
{
    if (n <= 0) {
        return 1;
    }

    const int32_t *p = (const int32_t *)player;

    int start0 = 0;
    int end0 = n;
    int start1 = 0;
    int end1 = 0;

    if ((unsigned)i < (unsigned)n) {
        end0 = i;
        start1 = i + 1;
        end1 = n;
    }

    for (int idx = start0; idx < end0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end0 - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
        vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        if (__riscv_vcpop_m_b32(m_nonzero, vl) != 0) {
            return 0;
        }
        idx += (int)vl;
    }

    for (int idx = start1; idx < end1; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end1 - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
        vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        if (__riscv_vcpop_m_b32(m_nonzero, vl) != 0) {
            return 0;
        }
        idx += (int)vl;
    }

    return 1;
}
