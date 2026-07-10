/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3569
 * Dataset record id: teacher::codenet_89001226c681b957_simple_seed::grounded_direct_v1
 * sample_id: codenet_89001226c681b957_simple_seed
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
int simple_seed(const char *restrict s, int n, const int *restrict k1, int i, int c1, int t) {
    do {
        ++i;
        ++c1;
    } while (i < n && s[i] == '1');

    t += (i < n && s[i] == '0') ? k1[(c1 - 1) % 5] : 0;
    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *restrict s, int n, const int *restrict k1, int i, int c1, int t)
{
    const int start = i + 1;
    if (start >= n)
        return t;

    const uint8_t *p = (const uint8_t *)(const void *)(s + start);
    size_t remaining = (size_t)(n - start);
    size_t offset = 0;
    int pos = n;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m8(remaining);
        vuint8m8_t bytes = __riscv_vle8_v_u8m8(p + offset, vl);
        vbool1_t not_one = __riscv_vmsne_vx_u8m8_b1(bytes, (uint8_t)'1', vl);
        long first = __riscv_vfirst_m_b1(not_one, vl);
        if (first >= 0) {
            pos = start + (int)offset + (int)first;
            break;
        }
        offset += vl;
        remaining -= vl;
    }

    c1 += pos - i;

    if (pos < n && s[pos] == '0') {
        t += k1[(c1 - 1) % 5];
    }

    return t;
}
