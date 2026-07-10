/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4928
 * Dataset record id: teacher::codenet_c0dc17f0f3f56949_simple_seed::grounded_direct_v1
 * sample_id: codenet_c0dc17f0f3f56949_simple_seed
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
int simple_seed(char *restrict c, int L)
{
    extern int atoi(const char *);
    for (int i = 0; i < L - 1; ++i) {
        for (int j = i + 1; j < L; ++j) {
            if (c[i] < c[j]) {
                char tmp = c[i];
                c[i] = c[j];
                c[j] = tmp;
            }
        }
    }
    return atoi(c);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(char *restrict c, int L)
{
    int atoi(const char *);
    if (L <= 1) return atoi(c);

    unsigned int cnt[256] = { 0u };
    for (int i = 0; i < L; ++i) {
        cnt[(unsigned int)(unsigned char)c[i]] += 1u;
    }

    const int char_signed = ((char)-1) < 0;
    size_t pos = 0;

    for (int key = 255; key >= 0; --key) {
        unsigned int byte = (unsigned int)key;
        if (char_signed) byte ^= 0x80u;

        unsigned int remaining = cnt[byte];
        if (!remaining) continue;

        const uint8_t b = (uint8_t)byte;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
            vuint8m1_t vb = __riscv_vmv_v_x_u8m1(b, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(c + pos), vb, vl);
            pos += vl;
            remaining -= (unsigned int)vl;
        }
    }

    return atoi(c);
}
