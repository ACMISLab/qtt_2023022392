/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2179
 * Dataset record id: teacher::codenet_4f3b8fa5f6228374_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f3b8fa5f6228374_simple_seed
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
void reorder_cards(int *cards, int N, int p, int c) {
    int left = p - 1;
    int len = left + c;
    int i;
    int tmp;
    if (left <= 0 || c <= 0 || len > N) {
        return;
    }
    for (i = 0; i < left / 2; ++i) {
        tmp = cards[i];
        cards[i] = cards[left - 1 - i];
        cards[left - 1 - i] = tmp;
    }
    for (i = 0; i < c / 2; ++i) {
        tmp = cards[left + i];
        cards[left + i] = cards[len - 1 - i];
        cards[len - 1 - i] = tmp;
    }
    for (i = 0; i < len / 2; ++i) {
        tmp = cards[i];
        cards[i] = cards[len - 1 - i];
        cards[len - 1 - i] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_cards(int *cards, int N, int p, int c)
{
    int left = p - 1;
    int len = left + c;
    if (left <= 0 || c <= 0 || len > N) {
        return;
    }

    if (left <= c) {
        int32_t *tmp = (int32_t *)__builtin_alloca((size_t)left * sizeof(int32_t));

        int i = 0;
        while (i < left) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(left - i));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + i), vl);
            __riscv_vse32_v_i32m4(tmp + i, v, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + left + i), vl);
            __riscv_vse32_v_i32m4((int32_t *)(cards + i), v, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < left) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(left - i));
            vint32m4_t v = __riscv_vle32_v_i32m4(tmp + i, vl);
            __riscv_vse32_v_i32m4((int32_t *)(cards + c + i), v, vl);
            i += (int)vl;
        }
    } else {
        int32_t *tmp = (int32_t *)__builtin_alloca((size_t)c * sizeof(int32_t));

        int i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + left + i), vl);
            __riscv_vse32_v_i32m4(tmp + i, v, vl);
            i += (int)vl;
        }

        int remaining = left;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
            remaining -= (int)vl;
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + remaining), vl);
            __riscv_vse32_v_i32m4((int32_t *)(cards + c + remaining), v, vl);
        }

        i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
            vint32m4_t v = __riscv_vle32_v_i32m4(tmp + i, vl);
            __riscv_vse32_v_i32m4((int32_t *)(cards + i), v, vl);
            i += (int)vl;
        }
    }
}
