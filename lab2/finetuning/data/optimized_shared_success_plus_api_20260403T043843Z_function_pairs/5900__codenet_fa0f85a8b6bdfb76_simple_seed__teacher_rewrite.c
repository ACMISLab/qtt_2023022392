/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5900
 * Dataset record id: teacher::codenet_fa0f85a8b6bdfb76_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa0f85a8b6bdfb76_simple_seed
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
int encode(const char *s, int (*f)(char)) {
    int res = 0;
    int num = 0;
    int has_num = 0;

    for (int i = 0; s[i] != '\0'; ++i) {
        char c = s[i];
        if (c >= '0' && c <= '9') {
            num = num * 10 + (c - '0');
            has_num = 1;
        } else {
            res += (has_num ? num : 1) * f(c);
            num = 0;
            has_num = 0;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode(const char *s, int (*f)(char))
{
    int res = 0;
    int num = 0;
    int has_num = 0;

    size_t len = __builtin_strlen(s);
    size_t i = 0;

    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if ((unsigned)(c - (unsigned char)'0') <= 9u) {
            num = num * 10 + (int)(c - (unsigned char)'0');
            has_num = 1;
            ++i;

            while (i < len) {
                size_t remaining = len - i;
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);
                vbool8_t ge0 = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'0', vl);
                vbool8_t le9 = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'9', vl);
                vbool8_t is_digit = __riscv_vmand_mm_b8(ge0, le9, vl);
                vbool8_t not_digit = __riscv_vmnot_m_b8(is_digit, vl);
                long first_not = __riscv_vfirst_m_b8(not_digit, vl);
                size_t run = (first_not < 0) ? vl : (size_t)first_not;

                for (size_t k = 0; k < run; ++k) {
                    unsigned char d = (unsigned char)s[i + k];
                    num = num * 10 + (int)(d - (unsigned char)'0');
                }
                i += run;

                if (first_not >= 0)
                    break;
            }
            continue;
        }

        {
            int weight = has_num ? num : 1;
            res += weight * f((char)c);
        }
        num = 0;
        has_num = 0;
        ++i;
    }

    return res;
}
