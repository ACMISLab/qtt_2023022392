/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0918
 * Dataset record id: teacher::codenet_1b94e37e80976e81_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b94e37e80976e81_simple_seed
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
int decode_keypad(const char *s, char *out) {
    int out_len = 0, count = 0, num = -1;
    for (int i = 0; s[i] != '\0'; ++i) {
        if (s[i] == '0') {
            if (num > 0) {
                const char *p = "";
                int len = 0;
                switch (num) {
                    case 1: p = ".,?!"; len = 4; break;
                    case 2: p = "abc"; len = 3; break;
                    case 3: p = "def"; len = 3; break;
                    case 4: p = "ghi"; len = 3; break;
                    case 5: p = "jkl"; len = 3; break;
                    case 6: p = "mno"; len = 3; break;
                    case 7: p = "pqrs"; len = 4; break;
                    case 8: p = "tuv"; len = 3; break;
                    case 9: p = "wxyz"; len = 4; break;
                }
                if (len > 0) out[out_len++] = p[(count + len - 1) % len];
            }
            count = 0;
            num = -1;
        } else {
            ++count;
            num = s[i] - '0';
        }
    }
    out[out_len] = '\0';
    return out_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_keypad(const char *s, char *out)
{
    int out_len = 0;

    const unsigned char *seg = (const unsigned char *)s;
    const unsigned char *p = seg;
    for (;;) {
        const unsigned char *q = p;
        for (;;) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)256);
            vuint8m8_t v = __riscv_vle8_v_u8m8(q, vl);

            vbool1_t m_zero = __riscv_vmseq_vx_u8m8_b1(v, (unsigned char)0, vl);
            vbool1_t m_delim = __riscv_vmseq_vx_u8m8_b1(v, (unsigned char)'0', vl);
            vbool1_t m_hit = __riscv_vmor_mm_b1(m_zero, m_delim, vl);

            long idx = __riscv_vfirst_m_b1(m_hit, vl);
            if (idx >= 0) {
                q += (size_t)idx;
                break;
            }
            q += vl;
        }

        unsigned char ch = *q;
        if (ch == 0) {
            break;
        }

        int count = (int)(q - seg);
        if (count > 0) {
            int num = (int)seg[count - 1] - (int)'0';

            const char *map = "";
            int len = 0;
            switch (num) {
                case 1: map = ".,?!"; len = 4; break;
                case 2: map = "abc";  len = 3; break;
                case 3: map = "def";  len = 3; break;
                case 4: map = "ghi";  len = 3; break;
                case 5: map = "jkl";  len = 3; break;
                case 6: map = "mno";  len = 3; break;
                case 7: map = "pqrs"; len = 4; break;
                case 8: map = "tuv";  len = 3; break;
                case 9: map = "wxyz"; len = 4; break;
            }
            if (len > 0) {
                out[out_len++] = map[(count + len - 1) % len];
            }
        }

        p = q + 1;
        seg = p;
    }

    out[out_len] = '\0';
    return out_len;
}
