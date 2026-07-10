/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3776
 * Dataset record id: teacher::codenet_912aa1c9c53f691b_simple_seed::grounded_direct_v1
 * sample_id: codenet_912aa1c9c53f691b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
char solve(char a, const char *bef, const char *aft) {
    for (int i = 0; *(bef + i) != '\0'; i++) {
        if (*(bef + i) == a) {
            return *(aft + i);
        }
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char solve(char a, const char *bef, const char *aft)
{
    const uint8_t target = (uint8_t)(unsigned char)a;
    size_t pos = 0;

    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)256);
        const uint8_t *p = (const uint8_t *)(bef + pos);

        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
        vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)0, vl);
        vbool8_t m_eq = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
        vbool8_t m_hit = __riscv_vmor_mm_b8(m_zero, m_eq, vl);

        long idx = __riscv_vfirst_m_b8(m_hit, vl);
        if (idx >= 0) {
            unsigned char ch = (unsigned char)bef[pos + (size_t)idx];
            if (ch == 0) {
                return a;
            }
            return aft[pos + (size_t)idx];
        }

        pos += vl;
    }
}
