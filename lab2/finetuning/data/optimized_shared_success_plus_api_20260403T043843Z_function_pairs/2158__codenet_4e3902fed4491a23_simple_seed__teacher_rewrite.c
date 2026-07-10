/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2158
 * Dataset record id: teacher::codenet_4e3902fed4491a23_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e3902fed4491a23_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int search_char(char *before, int n, char c) {
    char *p = before;
    before[n] = c;
    while (*p != c) {
        p++;
    }
    int idx = (int)(p - before);
    return idx < n ? idx : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search_char(char *before, int n, char c)
{
    before[n] = c;

    if (n <= 0) {
        return -1;
    }

    const uint8_t target = (uint8_t)c;
    const uint8_t *p = (const uint8_t *)before;

    int i = 0;
    for (;;) {
        size_t remaining = (size_t)(n - i + 1);
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
        long pos = __riscv_vfirst_m_b8(m, vl);
        if (pos >= 0) {
            int idx = i + (int)pos;
            return (idx < n) ? idx : -1;
        }
        i += (int)vl;
    }
}
