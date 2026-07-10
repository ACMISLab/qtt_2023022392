/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7106
 * Dataset record id: teacher::codenet_d14ee2bc132bb4f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_d14ee2bc132bb4f2_simple_seed
 * split: val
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
void looks(char *restrict n1, int len1, char *restrict n2, int len2, void (*fiset)(const char *, const char *)) {
    for (int i = 0; i < 4; ++i) {
        if (i == 1 || i == 3) {
            for (int l = 0, r = len1 - 1; l < r; ++l, --r) {
                char t = n1[l];
                n1[l] = n1[r];
                n1[r] = t;
            }
        }
        if (i == 2) {
            for (int l = 0, r = len2 - 1; l < r; ++l, --r) {
                char t = n2[l];
                n2[l] = n2[r];
                n2[r] = t;
            }
        }
        fiset(n1, n2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void looks(char *restrict n1, int len1, char *restrict n2, int len2, void (*fiset)(const char *, const char *))
{
    const ptrdiff_t neg_stride = (ptrdiff_t)-1;
    for (int i = 0; i < 4; ++i) {
        if (i == 1 || i == 3) {
            int l = 0;
            int r = len1 - 1;
            int k = (len1 > 1) ? (len1 >> 1) : 0;
            while (k > 0) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)k);
                vuint8m8_t vleft = __riscv_vle8_v_u8m8((const uint8_t *)n1 + l, vl);
                const uint8_t *right_base = (const uint8_t *)n1 + r;
                vuint8m8_t vright_rev = __riscv_vlse8_v_u8m8(right_base, neg_stride, vl);
                __riscv_vse8_v_u8m8((uint8_t *)n1 + l, vright_rev, vl);
                __riscv_vsse8_v_u8m8((uint8_t *)n1 + r, neg_stride, vleft, vl);
                l += (int)vl;
                r -= (int)vl;
                k -= (int)vl;
            }
        }

        if (i == 2) {
            int l = 0;
            int r = len2 - 1;
            int k = (len2 > 1) ? (len2 >> 1) : 0;
            while (k > 0) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)k);
                vuint8m8_t vleft = __riscv_vle8_v_u8m8((const uint8_t *)n2 + l, vl);
                const uint8_t *right_base = (const uint8_t *)n2 + r;
                vuint8m8_t vright_rev = __riscv_vlse8_v_u8m8(right_base, neg_stride, vl);
                __riscv_vse8_v_u8m8((uint8_t *)n2 + l, vright_rev, vl);
                __riscv_vsse8_v_u8m8((uint8_t *)n2 + r, neg_stride, vleft, vl);
                l += (int)vl;
                r -= (int)vl;
                k -= (int)vl;
            }
        }

        fiset(n1, n2);
    }
}
