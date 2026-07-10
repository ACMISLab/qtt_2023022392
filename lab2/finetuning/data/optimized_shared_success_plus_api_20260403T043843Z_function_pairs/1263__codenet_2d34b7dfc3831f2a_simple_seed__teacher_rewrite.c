/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1263
 * Dataset record id: teacher::codenet_2d34b7dfc3831f2a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d34b7dfc3831f2a_simple_seed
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
int parse_mcxi_value(const char *s, int n) {
    int ret = 0;
    for (int i = 1; i < n; ++i) {
        int base = 0;
        switch (s[i]) {
            case 'm': base = 1000; break;
            case 'c': base = 100; break;
            case 'x': base = 10; break;
            case 'i': base = 1; break;
            default: break;
        }
        if (base != 0) ret += (s[i - 1] - '0') * base;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_mcxi_value(const char *s, int n)
{
    if (n <= 1) return 0;

    const int8_t *digits = (const int8_t *)s;
    const int8_t *letters = (const int8_t *)s + 1;
    size_t len = (size_t)n - 1;

    size_t vlmax = __riscv_vsetvl_e32m4(len);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m4(len - i);

        vint8m1_t vletters = __riscv_vle8_v_i8m1(letters + i, vl);
        vint8m1_t vdigits = __riscv_vle8_v_i8m1(digits + i, vl);

        vint16m2_t vdig16 = __riscv_vwsub_vx_i16m2(vdigits, (int8_t)'0', vl);

        vint16m2_t vbase = __riscv_vmv_v_x_i16m2(0, vl);
        vbool8_t mm = __riscv_vmseq_vx_i8m1_b8(vletters, (int8_t)'m', vl);
        vbase = __riscv_vmerge_vxm_i16m2(vbase, (int16_t)1000, mm, vl);
        vbool8_t mc = __riscv_vmseq_vx_i8m1_b8(vletters, (int8_t)'c', vl);
        vbase = __riscv_vmerge_vxm_i16m2(vbase, (int16_t)100, mc, vl);
        vbool8_t mx = __riscv_vmseq_vx_i8m1_b8(vletters, (int8_t)'x', vl);
        vbase = __riscv_vmerge_vxm_i16m2(vbase, (int16_t)10, mx, vl);
        vbool8_t mi = __riscv_vmseq_vx_i8m1_b8(vletters, (int8_t)'i', vl);
        vbase = __riscv_vmerge_vxm_i16m2(vbase, (int16_t)1, mi, vl);

        vint32m4_t vprod = __riscv_vwmul_vv_i32m4(vdig16, vbase, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vprod, vl);

        i += vl;
    }

    int32_t tmp[1];
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    __riscv_vse32_v_i32m1(tmp, vsum, 1);
    return (int)tmp[0];
}
