/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3754
 * Dataset record id: teacher::codenet_906fc82189507a64_simple_seed::grounded_direct_v1
 * sample_id: codenet_906fc82189507a64_simple_seed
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
int reset_cnt_and_skip_zeros(const char *restrict str, int idx, int *restrict cnt) {
    *cnt = 0;
    while (str[idx] == '0') {
        idx++;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reset_cnt_and_skip_zeros(const char *restrict str, int idx, int *restrict cnt)
{
    *cnt = 0;

    while ((idx & 3) != 0) {
        char c = str[idx];
        if (c != '0') return idx;
        idx++;
    }

    const uint32_t pat = 0x30303030u;
    const int32_t neg_pat = -0x30303030;

    for (;;) {
        uintptr_t addr = (uintptr_t)(str + idx);
        size_t bytes_in_page = (size_t)(4096u - (addr & 4095u));
        size_t max_words = bytes_in_page >> 2;
        if (max_words == 0) {
            char c = str[idx];
            if (c != '0') return idx;
            idx++;
            continue;
        }

        size_t avl = max_words;
        if (avl > (size_t)64) avl = (size_t)64;
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(str + idx), vl);
        vint32m1_t diffv = __riscv_vadd_vx_i32m1(v, neg_pat, vl);

        int32_t diff_words[vl];
        __riscv_vse32_v_i32m1(diff_words, diffv, vl);

        for (size_t j = 0; j < vl; j++) {
            uint32_t diff = (uint32_t)diff_words[j];
            if (diff == 0) {
                idx += 4;
                continue;
            }

            uint32_t w = diff + pat;

            if ((unsigned int)(w & 0xFFu) != (unsigned int)'0') return idx;
            idx++;
            if ((unsigned int)((w >> 8) & 0xFFu) != (unsigned int)'0') return idx;
            idx++;
            if ((unsigned int)((w >> 16) & 0xFFu) != (unsigned int)'0') return idx;
            idx++;
            if ((unsigned int)((w >> 24) & 0xFFu) != (unsigned int)'0') return idx;
            idx++;
        }
    }
}
