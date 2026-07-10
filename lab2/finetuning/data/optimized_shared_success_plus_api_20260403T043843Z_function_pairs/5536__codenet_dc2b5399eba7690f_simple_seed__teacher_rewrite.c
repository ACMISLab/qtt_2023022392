/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5536
 * Dataset record id: teacher::codenet_dc2b5399eba7690f_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc2b5399eba7690f_simple_seed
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
int compute_weighted_ops(const char *s, int n, const char op[4], const int mul[4]) {
    int res = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < n; ++j) {
            if (s[j] == op[i]) {
                if (j > 0 && s[j - 1] >= '0' && s[j - 1] <= '9') {
                    res += mul[i] * (s[j - 1] - '0');
                } else {
                    res += mul[i];
                }
                break;
            }
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_weighted_ops(const char *s, int n, const char op[4], const int mul[4])
{
    int res = 0;

    for (int i = 0; i < 4; ++i) {
        int found = -1;
        unsigned char target = (unsigned char)op[i];

        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - j));
            vuint8m8_t bytes = __riscv_vle8_v_u8m8((const unsigned char *)(s + j), vl);
            vbool1_t meq = __riscv_vmseq_vx_u8m8_b1(bytes, target, vl);
            long idx = __riscv_vfirst_m_b1(meq, vl);
            if (idx >= 0) {
                found = j + (int)idx;
                break;
            }
            j += (int)vl;
        }

        if (found >= 0) {
            int addv = mul[i];
            if (found > 0) {
                char prev = s[found - 1];
                if (prev >= '0' && prev <= '9') {
                    addv = mul[i] * (prev - '0');
                }
            }
            res += addv;
        }
    }

    return res;
}
