/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7273
 * Dataset record id: teacher::codenet_582259b66d87208a_simple_seed::grounded_direct_v1
 * sample_id: codenet_582259b66d87208a_simple_seed
 * split: test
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
int simple_seed(const char *restrict src, int n)
{
    int total = 0;
    for (int pos = 0, len = n; pos < len; pos++) {
        int ch, sectlen = pos;
        for (ch = (unsigned char)src[pos]; pos < len && src[pos] != '0'; pos++) {
        }
        sectlen = pos - sectlen - 1;
        {
            int idx = ch - '0';
            total += (idx != 0) ? sectlen : 0;
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *restrict src, int n)
{
    int total = 0;
    if (n <= 0) return 0;

    const uint8_t *p = (const uint8_t *)src;
    int pos = 0;
    while (pos < n) {
        uint8_t ch = p[pos];
        if (ch == (uint8_t)'0') {
            pos++;
            continue;
        }

        int scan = pos + 1;
        int end = n;
        while (scan < n) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - scan));
            vuint8m8_t v = __riscv_vle8_v_u8m8(p + scan, vl);
            vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'0', vl);
            long first = __riscv_vfirst_m_b1(m, vl);
            if (first >= 0) {
                end = scan + (int)first;
                break;
            }
            scan += (int)vl;
        }

        total += end - pos - 1;
        pos = end + 1;
    }

    return total;
}
