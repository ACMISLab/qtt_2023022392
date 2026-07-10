/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5987
 * Dataset record id: teacher::codenet_1908c5b235f0cb07_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1908c5b235f0cb07_simple_seed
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
int map_simple_seed(const char *in, int n, const int digit[8], const int letter[4]) {
    const char *suu = "23456789";
    const char *alpha = "ABCD";
    int memo = 0;
    for (int i = 0; i < n; ++i) {
        char c = in[i];
        if (c >= '0' && c <= '9') {
            for (int t = 0; t < 8; ++t) {
                if (suu[t] == c) {
                    memo = digit[t];
                    break;
                }
            }
        } else {
            for (int t = 0; t < 4; ++t) {
                if (alpha[t] == c) {
                    memo = letter[t];
                    break;
                }
            }
        }
    }
    return memo;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int map_simple_seed(const char *in, int n, const int digit[8], const int letter[4])
{
    if (n <= 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)in;
    int i = n;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)i);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(p + (i - 1), -1, vl);

        vbool8_t ge2 = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'2', vl);
        vbool8_t le9 = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'9', vl);
        vbool8_t mdigit = __riscv_vmand_mm_b8(ge2, le9, vl);

        vbool8_t geA = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'A', vl);
        vbool8_t leD = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'D', vl);
        vbool8_t mletter = __riscv_vmand_mm_b8(geA, leD, vl);

        vbool8_t m = __riscv_vmor_mm_b8(mdigit, mletter, vl);
        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            int pos = (i - 1) - (int)idx;
            unsigned char uc = (unsigned char)in[pos];
            if (uc >= (unsigned char)'2' && uc <= (unsigned char)'9') {
                return digit[(int)(uc - (unsigned char)'2')];
            }
            if (uc >= (unsigned char)'A' && uc <= (unsigned char)'D') {
                return letter[(int)(uc - (unsigned char)'A')];
            }
        }

        i -= (int)vl;
    }

    return 0;
}
