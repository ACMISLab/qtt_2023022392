/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5063
 * Dataset record id: teacher::codenet_c6849c7789328334_simple_seed::grounded_direct_v1
 * sample_id: codenet_c6849c7789328334_simple_seed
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
int extract_token_simple(const char *restrict input, char *restrict output) {
    int i = 0;
    int j = 0;
    int c = (unsigned char)input[i];

    while (c != '\0' && c < ' ') {
        ++i;
        c = (unsigned char)input[i];
    }
    while (c >= ' ') {
        output[j] = (char)c;
        ++j;
        ++i;
        c = (unsigned char)input[i];
    }
    output[j] = '\0';
    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_token_simple(const char *restrict input, char *restrict output)
{
    const unsigned char *p = (const unsigned char *)input;
    unsigned char *q = (unsigned char *)output;

    size_t i = 0;
    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1(64);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
        vbool8_t m_ge_space = __riscv_vmsgeu_vx_u8m1_b8(v, (unsigned char)' ', vl);
        vbool8_t m_stop = __riscv_vmor_mm_b8(m_zero, m_ge_space, vl);
        long pos = __riscv_vfirst_m_b8(m_stop, vl);
        if (pos >= 0) {
            i += (size_t)pos;
            break;
        }
        i += vl;
    }

    if (p[i] == 0) {
        q[0] = 0;
        return 0;
    }

    size_t j = 0;
    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1(64);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        vbool8_t m_stop = __riscv_vmsltu_vx_u8m1_b8(v, (unsigned char)' ', vl);
        long pos = __riscv_vfirst_m_b8(m_stop, vl);
        if (pos >= 0) {
            if (pos != 0) {
                vbool8_t m_prefix = __riscv_vmsbf_m_b8(m_stop, vl);
                __riscv_vse8_v_u8m1_m(m_prefix, q + j, v, vl);
                j += (size_t)pos;
            }
            break;
        }
        __riscv_vse8_v_u8m1(q + j, v, vl);
        i += vl;
        j += vl;
    }

    q[j] = 0;
    return (int)j;
}
