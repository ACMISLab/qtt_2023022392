/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1213
 * Dataset record id: teacher::codenet_2b1db7584d598372_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b1db7584d598372_simple_seed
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
char *simple_seed_format_u32(unsigned int n, int N, char *restrict out) {
    unsigned int t = n;
    int digits = 1;
    while (t >= 10u) {
        t /= 10u;
        ++digits;
    }

    int len = digits;
    if (len < N) {
        len = N;
    }

    int pad = len - digits;
    for (int i = 0; i < pad; ++i) {
        out[i] = '0';
    }

    unsigned int x = n;
    for (int i = len - 1; i >= pad; --i) {
        out[i] = (char)('0' + (x % 10u));
        x /= 10u;
    }

    out[len] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * simple_seed_format_u32(unsigned int n, int N, char *restrict out)
{
    unsigned int t = n;
    int digits = 1;
    while (t >= 10u) {
        t /= 10u;
        ++digits;
    }

    int len = digits;
    if (len < N) {
        len = N;
    }

    int pad = len - digits;
    for (int i = 0; i < pad; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(pad - i));
        vuint8m1_t vfill = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)(out + i), vfill, vl);
        i += (int)vl;
    }

    unsigned int x = n;
    for (int i = len - 1; i >= pad; --i) {
        out[i] = (char)('0' + (x % 10u));
        x /= 10u;
    }

    out[len] = '\0';
    return out;
}
