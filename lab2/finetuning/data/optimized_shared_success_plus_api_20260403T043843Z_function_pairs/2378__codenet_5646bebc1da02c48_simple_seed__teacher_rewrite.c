/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2378
 * Dataset record id: teacher::codenet_5646bebc1da02c48_simple_seed::grounded_direct_v1
 * sample_id: codenet_5646bebc1da02c48_simple_seed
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
char table_lookup(const char *keys, const char *values, int n, char c) {
    int l = 0, r = n;
    while (r - l >= 1) {
        int i = (l + r) / 2;
        char k = keys[i];
        if (k == c) {
            return values[i];
        } else if (k < c) {
            l = i + 1;
        } else {
            r = i;
        }
    }
    return ' ';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char table_lookup(const char *keys, const char *values, int n, char c)
{
    if (n <= 0) return ' ';

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvlmax_e8m1();
    size_t i = 0;

    for (; i + vlmax <= n_u; i += vlmax) {
        const vint8m1_t vk = __riscv_vle8_v_i8m1((const int8_t *)(keys + i), vlmax);
        const vbool8_t m = __riscv_vmseq_vx_i8m1_b8(vk, (int8_t)c, vlmax);
        const long pos = __riscv_vfirst_m_b8(m, vlmax);
        if (pos >= 0) {
            return values[i + (size_t)pos];
        }
    }

    const size_t remaining = n_u - i;
    if (remaining) {
        const size_t vl = __riscv_vsetvl_e8m1(remaining);
        const vint8m1_t vk = __riscv_vle8_v_i8m1((const int8_t *)(keys + i), vl);
        const vbool8_t m = __riscv_vmseq_vx_i8m1_b8(vk, (int8_t)c, vl);
        const long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            return values[i + (size_t)pos];
        }
    }

    return ' ';
}
