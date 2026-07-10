/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2562
 * Dataset record id: teacher::codenet_5c8f62fa20ceb360_simple_seed::grounded_direct_v1
 * sample_id: codenet_5c8f62fa20ceb360_simple_seed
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
int roman_simple_value(const char *s) {
    int p = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int q = 1;
        char c = s[i];
        if (c >= '2' && c <= '9' && s[i + 1] != '\0') {
            q = c - '0';
            c = s[++i];
        }
        switch (c) {
            case 'm':
                p += q * 1000;
                break;
            case 'c':
                p += q * 100;
                break;
            case 'x':
                p += q * 10;
                break;
            case 'i':
                p += q;
                break;
            default:
                break;
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int roman_simple_value(const char *s)
{
    const unsigned long vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int contrib[vlmax];
    unsigned long out = 0;

    for (int i = 0; s[i] != '\0'; ++i) {
        int q = 1;
        char c = s[i];
        if (c >= '2' && c <= '9' && s[i + 1] != '\0') {
            q = c - '0';
            c = s[++i];
        }

        int v = 0;
        switch (c) {
            case 'm':
                v = q * 1000;
                break;
            case 'c':
                v = q * 100;
                break;
            case 'x':
                v = q * 10;
                break;
            case 'i':
                v = q;
                break;
            default:
                v = 0;
                break;
        }

        contrib[out++] = v;

        if (out == vlmax) {
            const vint32m1_t v_contrib = __riscv_vle32_v_i32m1(contrib, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(v_contrib, vlmax), vlmax);
            out = 0;
        }
    }

    if (out) {
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)out, vlmax);
        const vint32m1_t v_contrib = __riscv_vle32_v_i32m1_tum(m, vzero32, contrib, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(v_contrib, vlmax), vlmax);
    }

    const vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(v_sum);
}
