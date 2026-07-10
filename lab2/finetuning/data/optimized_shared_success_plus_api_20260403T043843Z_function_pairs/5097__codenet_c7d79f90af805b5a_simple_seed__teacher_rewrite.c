/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5097
 * Dataset record id: teacher::codenet_c7d79f90af805b5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7d79f90af805b5a_simple_seed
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
int simple_seed_match_weight(const char *s, int n, const char op[4], const int mul[4]) {
    int res = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < n; ++j) {
            if (s[j] != op[i]) {
                continue;
            }
            if (j == 0 || s[j - 1] < '0' || s[j - 1] > '9') {
                res += mul[i];
            } else {
                res += mul[i] * (s[j - 1] - '0');
            }
            break;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_match_weight(const char *s, int n, const char op[4], const int mul[4])
{
    int res = 0;

    for (int i = 0; i < 4; ++i) {
        int pos = -1;
        const uint8_t target = (uint8_t)op[i];

        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - j));
            vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + j), vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
            long first = __riscv_vfirst_m_b8(m, vl);
            if (first >= 0) {
                pos = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        if (pos >= 0) {
            if (pos == 0) {
                res += mul[i];
            } else {
                const char prev = s[pos - 1];
                if ((unsigned)(prev - '0') <= 9u) {
                    res += mul[i] * (prev - '0');
                } else {
                    res += mul[i];
                }
            }
        }
    }

    return res;
}
