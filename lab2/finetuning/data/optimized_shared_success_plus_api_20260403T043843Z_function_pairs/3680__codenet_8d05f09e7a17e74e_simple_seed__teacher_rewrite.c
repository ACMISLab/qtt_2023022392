/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3680
 * Dataset record id: teacher::codenet_8d05f09e7a17e74e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8d05f09e7a17e74e_simple_seed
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
int compute_score(const char *s, int n, const char c[4], const int t[4]) {
    int ret = 0;
    for (int i = 0; i < n; ++i) {
        int w = (s[i] == c[0]) ? t[0]
              : (s[i] == c[1]) ? t[1]
              : (s[i] == c[2]) ? t[2]
              : (s[i] == c[3]) ? t[3]
              : 0;
        int mul = (i > 0 && s[i - 1] >= '0' && s[i - 1] <= '9') ? (s[i - 1] - '0') : 1;
        ret += w * mul;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_score(const char *s, int n, const char c[4], const int t[4])
{
    if (n <= 0) {
        return 0;
    }

    int32_t wmap[256] = {0};
    for (int j = 3; j >= 0; --j) {
        wmap[(unsigned char)c[j]] = (int32_t)t[j];
    }

    int32_t mulmap[256];
    for (int v = 0; v < 256; ++v) {
        unsigned char ch = (unsigned char)v;
        mulmap[v] = (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') ? (int32_t)(ch - (unsigned char)'0') : 1;
    }

    int ret = (int)wmap[(unsigned char)s[0]];
    int i = 1;

    if (i >= n) {
        return ret;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)(n - i));
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

        vuint8m1_t vcur = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);
        vuint8m1_t vprev = __riscv_vle8_v_u8m1((const uint8_t *)(s + i - 1), vl);

        vuint16m2_t vcur16 = __riscv_vwcvtu_x_x_v_u16m2(vcur, vl);
        vuint16m2_t vprev16 = __riscv_vwcvtu_x_x_v_u16m2(vprev, vl);
        vuint16m2_t vcur_off = __riscv_vmul_vx_u16m2(vcur16, 4, vl);
        vuint16m2_t vprev_off = __riscv_vmul_vx_u16m2(vprev16, 4, vl);

        vint32m4_t vw = __riscv_vluxei16_v_i32m4((const int32_t *)wmap, vcur_off, vl);
        vint32m4_t vmul = __riscv_vluxei16_v_i32m4((const int32_t *)mulmap, vprev_off, vl);
        vint32m4_t vprod = __riscv_vmul_vv_i32m4(vw, vmul, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vprod, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    int32_t sum0 = 0;
    __riscv_vse32_v_i32m1(&sum0, vsum, 1);
    ret += (int)sum0;
    return ret;
}
