/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5303
 * Dataset record id: teacher::codenet_d2bce1bda7e66a52_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2bce1bda7e66a52_simple_seed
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
char *x(char *restrict s, char cs, const char *restrict se) {
    int i = 0;
    while (s[i] != '\0') {
        int j = 0;
        int hit = 0;
        while (se[j] != '\0') {
            hit |= (s[i] == se[j]);
            ++j;
        }
        s[i] = hit ? cs : s[i];
        ++i;
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * x(char *restrict s, char cs, const char *restrict se)
{
    const unsigned char replace = (unsigned char)cs;
    const unsigned char *const se_u = (const unsigned char *)se;

    size_t n = 0;
    while (s[n] != '\0') {
        ++n;
    }

    size_t se_len = 0;
    while (se[se_len] != '\0') {
        ++se_len;
    }
    if (n == 0 || se_len == 0) {
        return s;
    }

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - i);
        vuint8m1_t vs = __riscv_vle8_v_u8m1((const unsigned char *)(s + i), vl);

        vbool8_t mhit = __riscv_vmseq_vx_u8m1_b8(vs, se_u[0], vl);
        for (size_t j = 1; j < se_len; ++j) {
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vs, se_u[j], vl);
            mhit = __riscv_vmor_mm_b8(mhit, m, vl);
        }

        vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(vs, replace, mhit, vl);
        __riscv_vse8_v_u8m1((unsigned char *)(s + i), vout, vl);
        i += vl;
    }

    return s;
}
