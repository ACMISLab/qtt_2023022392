/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6335
 * Dataset record id: teacher::codenet_567ac4fcda699f50_simple_seed::skeleton_first_v1
 * sample_id: codenet_567ac4fcda699f50_simple_seed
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
int decode_t9_sections(const char *restrict src, int n, char *restrict dst)
{
    int out = 0;
    for (int pos = 0; pos < n; ++pos) {
        int start = pos;
        int ch = (unsigned char)src[pos];
        while (pos < n && src[pos] != '0') {
            ++pos;
        }
        int sectlen = pos - start - 1;
        int idx = ch - '0';
        const char *text = 0;
        int length = 0;

        switch (idx) {
            case 2: text = "abc";  length = 3; break;
            case 3: text = "def";  length = 3; break;
            case 4: text = "ghi";  length = 3; break;
            case 5: text = "jkl";  length = 3; break;
            case 6: text = "mno";  length = 3; break;
            case 7: text = "pqrs"; length = 4; break;
            case 8: text = "tuv";  length = 3; break;
            case 9: text = "wxyz"; length = 4; break;
            default: break;
        }

        if (length > 0 && sectlen >= 0) {
            dst[out] = text[sectlen % length];
            ++out;
        }
    }
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_t9_sections(const char *restrict src, int n, char *restrict dst)
{
    int out = 0;
    int pos = 0;

    while (pos < n) {
        int start = pos;
        unsigned char ch = (unsigned char)src[start];

        int end = start;
        {
            const uint8_t *p = (const uint8_t *)(src + end);
            size_t remaining = (size_t)(n - end);
            size_t vlmax = __riscv_vsetvlmax_e8m8();

            while (remaining >= vlmax) {
                vuint8m8_t v = __riscv_vle8_v_u8m8(p, vlmax);
                vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'0', vlmax);
                long first = __riscv_vfirst_m_b1(m, vlmax);
                if (first >= 0) {
                    end += (int)first;
                    goto found_delim;
                }
                p += vlmax;
                end += (int)vlmax;
                remaining -= vlmax;
            }

            if (remaining) {
                size_t vl = __riscv_vsetvl_e8m8(remaining);
                vuint8m8_t v = __riscv_vle8_v_u8m8(p, vl);
                vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'0', vl);
                long first = __riscv_vfirst_m_b1(m, vl);
                if (first >= 0) {
                    end += (int)first;
                    goto found_delim;
                }
                end += (int)vl;
            }
        found_delim:;
        }

        int sectlen = end - start - 1;
        int idx = (int)ch - (int)'0';
        const char *text = 0;
        int length = 0;

        switch (idx) {
            case 2: text = "abc";  length = 3; break;
            case 3: text = "def";  length = 3; break;
            case 4: text = "ghi";  length = 3; break;
            case 5: text = "jkl";  length = 3; break;
            case 6: text = "mno";  length = 3; break;
            case 7: text = "pqrs"; length = 4; break;
            case 8: text = "tuv";  length = 3; break;
            case 9: text = "wxyz"; length = 4; break;
            default: break;
        }

        if (length > 0 && sectlen >= 0) {
            dst[out] = text[sectlen % length];
            ++out;
        }

        pos = end + 1;
    }

    return out;
}
