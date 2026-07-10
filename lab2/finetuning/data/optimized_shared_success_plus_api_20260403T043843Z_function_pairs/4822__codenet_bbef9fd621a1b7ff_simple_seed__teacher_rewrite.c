/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4822
 * Dataset record id: teacher::codenet_bbef9fd621a1b7ff_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbef9fd621a1b7ff_simple_seed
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
void create(int max, unsigned char *restrict prime) {
    for (int i = 0; i <= max; ++i) {
        prime[i] = 0;
    }
    for (int i = 3; i <= max; i += 2) {
        prime[i] = 1;
    }
    if (max >= 2) {
        prime[2] = 1;
    }
    int limit = 1;
    while ((long long)limit * (long long)limit <= (long long)max) {
        ++limit;
    }
    (void)limit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void create(int max, unsigned char *restrict prime)
{
    int limit = 1;
    while ((long long)limit * (long long)limit <= (long long)max) {
        ++limit;
    }
    (void)limit;

    if (max < 0) {
        return;
    }

    if (max >= 0) prime[0] = 0;
    if (max >= 1) prime[1] = 0;
    if (max >= 2) prime[2] = 1;
    if (max >= 3) prime[3] = 1;

    int start = 4;
    if (start > max) {
        return;
    }

    while (start <= max && (((uintptr_t)(prime + start)) & 3u)) {
        prime[start] = (unsigned char)((start & 1) ? 1 : 0);
        ++start;
    }

    if (start > max) {
        return;
    }

    size_t remaining_bytes = (size_t)(max - start + 1);
    size_t word_count = remaining_bytes / 4u;
    size_t byte_tail = remaining_bytes - word_count * 4u;

    if (word_count) {
        int32_t pattern = (start & 1) ? (int32_t)0x00010001 : (int32_t)0x01000100;
        int32_t *p32 = (int32_t *)(void *)(prime + start);

        size_t w = 0;
        while (w < word_count) {
            size_t vl = __riscv_vsetvl_e32m8(word_count - w);
            vint32m8_t vpat = __riscv_vmv_v_x_i32m8(pattern, vl);
            __riscv_vse32_v_i32m8(p32 + w, vpat, vl);
            w += vl;
        }
    }

    int tail_base = start + (int)(word_count * 4u);
    for (int j = 0; j < (int)byte_tail; ++j) {
        int idx = tail_base + j;
        prime[idx] = (unsigned char)((idx & 1) ? 1 : 0);
    }
}
