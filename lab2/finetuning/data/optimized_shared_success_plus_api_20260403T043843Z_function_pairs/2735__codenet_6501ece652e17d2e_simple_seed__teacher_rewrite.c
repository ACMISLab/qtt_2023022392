/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2735
 * Dataset record id: teacher::codenet_6501ece652e17d2e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6501ece652e17d2e_simple_seed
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
char *to_s(long long n, char *restrict out) {
    int len = 0;
    while (n) {
        out[len++] = (char)(n % 10 + '0');
        n /= 10;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        char t = out[i];
        out[i] = out[j];
        out[j] = t;
        ++i;
        --j;
    }

    out[len] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * to_s(long long n, char *restrict out)
{
    int8_t digits[32];
    int len = 0;

    while (n) {
        digits[len++] = (int8_t)(n % 10);
        n /= 10;
    }

    for (int i = 0, j = len - 1; i < j; ++i, --j) {
        int8_t t = digits[i];
        digits[i] = digits[j];
        digits[j] = t;
    }

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(digits + i), vl);
        vint8m1_t va = __riscv_vadd_vx_i8m1(v, (int8_t)'0', vl);
        __riscv_vse8_v_i8m1((int8_t *)(out + i), va, vl);
        i += (int)vl;
    }

    out[len] = '\0';
    return out;
}
