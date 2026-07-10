/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5250
 * Dataset record id: teacher::codenet_cff18ae2c9b22566_simple_seed::grounded_direct_v1
 * sample_id: codenet_cff18ae2c9b22566_simple_seed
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
int readchar(const char *s, int n) {
    for (int i = 0; i < n; ++i) {
        int ch = (unsigned char)s[i];
        if (ch != '\n' && ch != '\r') return ch;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int readchar(const char *s, int n)
{
    if (n <= 0) {
        return -1;
    }

    const unsigned char *p = (const unsigned char *)s;
    int i = 0;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vs = __riscv_vle8_v_u8m1(p + (size_t)i, vl);

        vbool8_t m_nl = __riscv_vmseq_vx_u8m1_b8(vs, (unsigned char)'\n', vl);
        vbool8_t m_cr = __riscv_vmseq_vx_u8m1_b8(vs, (unsigned char)'\r', vl);
        vbool8_t m_bad = __riscv_vmor_mm_b8(m_nl, m_cr, vl);
        vbool8_t m_good = __riscv_vmnot_m_b8(m_bad, vl);

        long idx = __riscv_vfirst_m_b8(m_good, vl);
        if (idx >= 0) {
            return (int)p[(size_t)i + (size_t)idx];
        }

        i += (int)vl;
    }

    return -1;
}
