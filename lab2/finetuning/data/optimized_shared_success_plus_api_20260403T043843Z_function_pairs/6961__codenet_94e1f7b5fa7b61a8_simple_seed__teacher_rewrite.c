/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6961
 * Dataset record id: teacher::codenet_94e1f7b5fa7b61a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_94e1f7b5fa7b61a8_simple_seed
 * split: val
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
void read_int(const char *src, int *idx, int *in) {
    int c;
    int symbol = 1;
    while ((c = src[*idx]) == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v') {
        (*idx)++;
    }
    if (c == '-') {
        symbol = -1;
        *in = 0;
        (*idx)++;
    } else {
        *in = c - '0';
        (*idx)++;
    }
    while ((c = src[*idx]) >= '0' && c <= '9') {
        *in = (*in) * 10 + (c - '0');
        (*idx)++;
    }
    *in *= symbol;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void read_int(const char *src, int *idx, int *in)
{
    int i = *idx;
    const unsigned char *p = (const unsigned char *)src + i;

    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1(64);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);

        vbool8_t m =
            __riscv_vmor_mm_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)' ', vl),
                               __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'\n', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'\t', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'\r', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'\f', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'\v', vl), vl);

        vbool8_t nonspace = __riscv_vmnot_m_b8(m, vl);
        long pos = __riscv_vfirst_m_b8(nonspace, vl);
        if (pos >= 0) {
            p += (size_t)pos;
            i += (int)pos;
            break;
        }
        p += vl;
        i += (int)vl;
    }

    int symbol = 1;
    unsigned char c = *p;
    if (c == (unsigned char)'-') {
        symbol = -1;
        *in = 0;
        ++p;
        ++i;
    } else {
        *in = (int)c - (int)'0';
        ++p;
        ++i;
    }

    int value = *in;
    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1(64);
        vuint8m1_t bytes = __riscv_vle8_v_u8m1(p, vl);
        vuint8m1_t d = __riscv_vsub_vx_u8m1(bytes, (uint8_t)'0', vl);
        vbool8_t md = __riscv_vmsltu_vx_u8m1_b8(d, (uint8_t)10, vl);

        vbool8_t nondigit = __riscv_vmnot_m_b8(md, vl);
        long pos = __riscv_vfirst_m_b8(nondigit, vl);
        size_t n = (pos < 0) ? vl : (size_t)pos;

        for (size_t k = 0; k < n; ++k) {
            value = value * 10 + (int)(p[k] - (unsigned char)'0');
        }
        p += n;
        i += (int)n;

        if (pos >= 0) {
            break;
        }
    }

    *idx = i;
    *in = value * symbol;
}
