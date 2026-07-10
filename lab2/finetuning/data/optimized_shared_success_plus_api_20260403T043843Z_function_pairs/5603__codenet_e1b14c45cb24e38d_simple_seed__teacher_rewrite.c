/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5603
 * Dataset record id: teacher::codenet_e1b14c45cb24e38d_simple_seed::grounded_direct_v1
 * sample_id: codenet_e1b14c45cb24e38d_simple_seed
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
_Bool is_balanced(const char *restrict s, int l, int r) {
    int bad = 0;
    for (int i = l; i < r; ++i) {
        char c = s[i];
        bad += (c == ')') | (c == ']');
    }
    return bad == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool is_balanced(const char *restrict s, int l, int r)
{
    const uint8_t *p = (const uint8_t *)s + (size_t)l;
    size_t n = (r > l) ? (size_t)(r - l) : 0;

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - idx);
        vuint8m1_t vc = __riscv_vle8_v_u8m1(p + idx, vl);

        vbool8_t mp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vl);
        vbool8_t mb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vl);
        vbool8_t m = __riscv_vmor_mm_b8(mp, mb, vl);
        long found = __riscv_vfirst_m_b8(m, vl);
        if (found >= 0) {
            return 0;
        }

        idx += vl;
    }

    return 1;
}
