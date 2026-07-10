/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5458
 * Dataset record id: teacher::codenet_d9279c21ff578499_simple_seed::grounded_direct_v1
 * sample_id: codenet_d9279c21ff578499_simple_seed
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
void g(const char *restrict src, int n, char *restrict str) {
    int i = 0;
    while (i < n && (unsigned char)src[i] < ' ') {
        ++i;
    }
    int k = 0;
    while (i < n && (unsigned char)src[i] >= ' ') {
        str[k++] = src[i++];
    }
    str[k] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void g(const char *restrict src, int n, char *restrict str)
{
    if (n <= 0) {
        str[0] = '\0';
        return;
    }

    int i = 0;
    while (i < n && (unsigned char)src[i] < (unsigned char)' ') {
        ++i;
    }

    int j = i;
    while (j < n && (unsigned char)src[j] >= (unsigned char)' ') {
        ++j;
    }

    int len = j - i;

    const unsigned char *s = (const unsigned char *)src + i;
    unsigned char *d = (unsigned char *)str;
    int remaining = len;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
        vuint8m1_t v = __riscv_vle8_v_u8m1(s, vl);
        __riscv_vse8_v_u8m1(d, v, vl);
        s += vl;
        d += vl;
        remaining -= (int)vl;
    }

    str[len] = '\0';
}
