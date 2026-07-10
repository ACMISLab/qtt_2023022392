/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5916
 * Dataset record id: teacher::codenet_fbe04fe3fb5b5c3f_simple_seed::grounded_direct_v1
 * sample_id: codenet_fbe04fe3fb5b5c3f_simple_seed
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
int parse_digit_and_find_zero(const char *restrict s, int n, int *restrict pos, int *restrict c_out) {
    if (!s || !pos || !c_out || n <= 0) {
        return 0;
    }

    int p = *pos;
    if (p < 0 || p >= n) {
        return 0;
    }

    *c_out = s[p] - '0';

    while (p < n && s[p] != '0') {
        ++p;
    }

    *pos = p;
    return p < n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_digit_and_find_zero(const char *restrict s, int n, int *restrict pos, int *restrict c_out)
{
    if (!s || !pos || !c_out || n <= 0) {
        return 0;
    }

    int p = *pos;
    if (p < 0 || p >= n) {
        return 0;
    }

    *c_out = s[p] - '0';

    const uint8_t *u = (const uint8_t *)s;
    size_t idx = (size_t)p;
    size_t nn = (size_t)n;

    while (idx < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - idx);
        vuint8m1_t v = __riscv_vle8_v_u8m1(u + idx, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'0', vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            idx += (size_t)first;
            *pos = (int)idx;
            return 1;
        }
        idx += vl;
    }

    *pos = n;
    return 0;
}
