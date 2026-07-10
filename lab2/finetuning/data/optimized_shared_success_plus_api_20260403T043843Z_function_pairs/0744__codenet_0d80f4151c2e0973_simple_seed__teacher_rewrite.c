/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0744
 * Dataset record id: teacher::codenet_0d80f4151c2e0973_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d80f4151c2e0973_simple_seed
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
void eratos(int n, unsigned char *restrict prime) {
    for (int i = 0; i < n; ++i) {
        prime[i] = (unsigned char)(i > 1);
    }
    for (int i = 2; i <= n / i; ++i) {
        unsigned char keep = (unsigned char)(!prime[i]);
        int start = i * i;
        for (int j = start; j < n; j += i) {
            prime[j] = (unsigned char)(prime[j] & keep);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, unsigned char *restrict prime)
{
    if (n <= 0) return;

    prime[0] = (unsigned char)0;
    if (n == 1) return;
    prime[1] = (unsigned char)0;
    if (n == 2) return;

    int idx = 2;
    while (idx < n && (((uintptr_t)(prime + idx)) & 3u)) {
        prime[idx++] = (unsigned char)1;
    }

    int32_t *p32 = (int32_t *)(prime + idx);
    int word_count = (n - idx) >> 2;
    int w = 0;
    while (w < word_count) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(word_count - w));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)0x01010101, vl);
        __riscv_vse32_v_i32m8(p32 + w, v, vl);
        w += (int)vl;
    }

    idx += word_count * 4;
    while (idx < n) {
        prime[idx++] = (unsigned char)1;
    }

    if (n > 4) {
        int32_t *q32 = (int32_t *)(prime + 4);
        int q_words = (n - 4) >> 2;
        int qw = 0;
        while (qw < q_words) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(q_words - qw));
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)0x01000100, vl);
            __riscv_vse32_v_i32m8(q32 + qw, v, vl);
            qw += (int)vl;
        }
        for (int j = 4 + q_words * 4; j < n; j += 2) {
            prime[j] = (unsigned char)0;
        }
    }

    for (int i = 3; i <= n / i; i += 2) {
        if (!prime[i]) continue;
        int start = i * i;
        for (int j = start; j < n; j += i) {
            prime[j] = (unsigned char)0;
        }
    }
}
