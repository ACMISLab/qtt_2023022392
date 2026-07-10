/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6406
 * Dataset record id: teacher::codenet_bdfb50e2bdd93ea1_simple_seed::skeleton_first_v1
 * sample_id: codenet_bdfb50e2bdd93ea1_simple_seed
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
int search(const char *s, int *i, const char *c) {
    int b = (s[*i] == '[');
    int result = 0;
    int done = 0;
    for ((*i)++; s[*i] != '.' && done == 0; (*i)++) {
        char ch = s[*i];
        int hit = (ch == c[b]);
        int miss = (ch == c[1 - b]);
        result |= hit;
        done = hit | miss;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(const char *s, int *i, const char *c)
{
    int idx = *i;
    const int b = (s[idx] == '[');
    const unsigned char hit_ch = (unsigned char)c[b];
    const unsigned char miss_ch = (unsigned char)c[1 - b];

    idx++;
    const unsigned char *p = (const unsigned char *)s + idx;

    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)64);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);

        vbool8_t m_dot = __riscv_vmseq_vx_u8m1_b8(v, (unsigned char)'.', vl);
        vbool8_t m_hit = __riscv_vmseq_vx_u8m1_b8(v, hit_ch, vl);
        vbool8_t m_miss = __riscv_vmseq_vx_u8m1_b8(v, miss_ch, vl);
        vbool8_t m_stop = __riscv_vmor_mm_b8(__riscv_vmor_mm_b8(m_hit, m_miss, vl), m_dot, vl);

        long first = __riscv_vfirst_m_b8(m_stop, vl);
        if (first < 0) {
            p += vl;
            idx += (int)vl;
            continue;
        }

        const unsigned char ch = p[(size_t)first];
        if (ch == (unsigned char)'.') {
            idx += (int)first;
            *i = idx;
            return 0;
        }
        idx += (int)first + 1;
        *i = idx;
        return (ch == hit_ch);
    }
}
