/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6424
 * Dataset record id: teacher::codenet_f3ce2a513ad4e33d_simple_seed::skeleton_first_v1
 * sample_id: codenet_f3ce2a513ad4e33d_simple_seed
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
int simple_seed_rle(const char *restrict s, int n, char *restrict values, long long *restrict counts) {
    int m = 0;
    if (n <= 0) return 0;

    char current = s[0];
    long long x = 1;

    for (int i = 1; i < n; ++i) {
        if (s[i] == current) {
            x += 1;
        } else {
            values[m] = current;
            counts[m] = x;
            ++m;
            current = s[i];
            x = 1;
        }
    }

    values[m] = current;
    counts[m] = x;
    return m + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_rle(const char *restrict s, int n, char *restrict values, long long *restrict counts)
{
    int m = 0;
    if (n <= 0) return 0;

    unsigned char current = (unsigned char)s[0];
    long long x = 1;
    int i = 1;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));

        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(const void *)(s + i), vl);
        vbool1_t mdiff = __riscv_vmsne_vx_u8m8_b1(v, current, vl);
        long pos = __riscv_vfirst_m_b1(mdiff, vl);

        if (pos < 0) {
            x += (long long)vl;
            i += (int)vl;
            continue;
        }

        x += (long long)pos;
        values[m] = (char)current;
        counts[m] = x;
        ++m;

        current = (unsigned char)s[i + (int)pos];
        x = 1;
        i += (int)pos + 1;
    }

    values[m] = (char)current;
    counts[m] = x;
    return m + 1;
}
