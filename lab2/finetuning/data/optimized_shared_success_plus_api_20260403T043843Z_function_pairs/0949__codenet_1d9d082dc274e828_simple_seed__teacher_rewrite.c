/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0949
 * Dataset record id: teacher::codenet_1d9d082dc274e828_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d9d082dc274e828_simple_seed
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
void simple_seed_copy_prefix(const char *restrict str, char *restrict res, int pos, int check) {
    if (check != 0 && check != 2) {
        for (int i = 0; i <= pos; ++i) {
            res[i] = str[i];
        }
    } else if (check == 0 || check == 2) {
        for (int i = 0; i <= pos; ++i) {
            res[i] = str[pos - i];
        }
    }

    if (check == 0) {
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_copy_prefix(const char *restrict str, char *restrict res, int pos, int check)
{
    if (check != 0 && check != 2) {
        int n = pos + 1;
        if (n > 0) {
            int i = 0;

            while (i < n && ((((unsigned long)(str + i) | (unsigned long)(res + i)) & 3ul) != 0)) {
                res[i] = str[i];
                ++i;
            }

            {
                int remaining = n - i;
                int word_count = remaining >> 2;
                const int32_t __attribute__((__may_alias__)) *s32 = (const void *)(str + i);
                int32_t __attribute__((__may_alias__)) *d32 = (void *)(res + i);

                int w = 0;
                while (w < word_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(word_count - w));
                    vint32m1_t v = __riscv_vle32_v_i32m1(s32 + w, vl);
                    __riscv_vse32_v_i32m1(d32 + w, v, vl);
                    w += (int)vl;
                }

                i += (word_count << 2);
            }

            while (i < n) {
                res[i] = str[i];
                ++i;
            }
        }
    } else if (check == 0 || check == 2) {
        int n = pos + 1;
        if (n > 0) {
            const uint8_t *s = (const uint8_t *)(const void *)str;
            uint8_t *d = (uint8_t *)(void *)res;
            int i = 0;

            for (; i < n; ) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
                const uint8_t *base = s + (pos - i);
                vuint8m1_t v = __riscv_vlse8_v_u8m1(base, (ptrdiff_t)-1, vl);
                __riscv_vse8_v_u8m1(d + i, v, vl);
                i += (int)vl;
            }
        }
    }

    if (check == 0) {
    }
}
