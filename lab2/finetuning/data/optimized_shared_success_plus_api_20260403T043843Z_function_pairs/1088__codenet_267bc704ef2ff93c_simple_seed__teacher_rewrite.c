/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1088
 * Dataset record id: teacher::codenet_267bc704ef2ff93c_simple_seed::grounded_direct_v1
 * sample_id: codenet_267bc704ef2ff93c_simple_seed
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
void shuffle(int *card, int p, int c) {
    int left, right, tmp;
    for (left = 1, right = p - 1; left < right; ++left, --right) {
        tmp = card[left];
        card[left] = card[right];
        card[right] = tmp;
    }
    for (left = p, right = p + c - 1; left < right; ++left, --right) {
        tmp = card[left];
        card[left] = card[right];
        card[right] = tmp;
    }
    for (left = 1, right = p + c - 1; left < right; ++left, --right) {
        tmp = card[left];
        card[left] = card[right];
        card[right] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shuffle(int *card, int p, int c)
{
    int left, right, t;

    long long nll = (long long)p + (long long)c - 1LL;
    if (p <= 0 || c <= 0 || nll <= 1LL || nll > 0x7fffffffLL) {
        for (left = 1, right = p - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        for (left = p, right = p + c - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        for (left = 1, right = p + c - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        return;
    }

    int32_t *card32 = (int32_t *)card;
    int lenA = p - 1;
    int lenB = c;
    if (lenA <= 0 || lenB <= 0) {
        for (left = 1, right = p - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        for (left = p, right = p + c - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        for (left = 1, right = p + c - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        return;
    }

    int minLen = lenA < lenB ? lenA : lenB;
    if (minLen > 16384) {
        for (left = 1, right = p - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        for (left = p, right = p + c - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        for (left = 1, right = p + c - 1; left < right; ++left, --right) {
            t = card[left];
            card[left] = card[right];
            card[right] = t;
        }
        return;
    }

    int32_t tmpbuf[minLen];

    if (lenB <= lenA) {
        int i = 0;
        while (i < lenB) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lenB - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card32 + p + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(tmpbuf + i), v, vl);
            i += (int)vl;
        }

        i = lenA;
        while (i > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)i);
            i -= (int)vl;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card32 + 1 + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card32 + 1 + lenB + i), v, vl);
        }

        i = 0;
        while (i < lenB) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lenB - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmpbuf + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card32 + 1 + i), v, vl);
            i += (int)vl;
        }
    } else {
        int i = 0;
        while (i < lenA) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lenA - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card32 + 1 + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(tmpbuf + i), v, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < lenB) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lenB - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card32 + p + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card32 + 1 + i), v, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < lenA) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lenA - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmpbuf + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card32 + 1 + lenB + i), v, vl);
            i += (int)vl;
        }
    }
}
