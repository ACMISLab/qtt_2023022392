/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0698
 * Dataset record id: teacher::codenet_09a06a00879661d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_09a06a00879661d3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void codenet_simple_seed_fp_v1_simple_seed(float *restrict out, const float *restrict in, int n,
                                          const char *restrict input, int input_len, int *restrict pos)
{
    double __x = 0.0;
    double __fg = 1.0;
    int p = *pos;

    char __c = (p < input_len) ? input[p++] : (char)0;

    while (__c != 0) {
        unsigned char uc = (unsigned char)__c;
        int is_d = ((unsigned)(uc - (unsigned char)'0') < 10u);
        if (is_d || __c == '-') break;
        __c = (p < input_len) ? input[p++] : (char)0;
    }

    if (__c == '-') {
        __fg = -1.0;
        __c = (p < input_len) ? input[p++] : (char)0;
    }

    while (__c != 0) {
        unsigned char uc = (unsigned char)__c;
        if ((unsigned)(uc - (unsigned char)'0') >= 10u) break;
        __x = __x * 10.0 + (double)(__c - '0');
        __c = (p < input_len) ? input[p++] : (char)0;
    }

    *pos = p;

    float scale = (float)(__fg * __x);
    int i = 0;
    while (i < n) {
        out[i] = in[i] * scale;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(float *restrict out, const float *restrict in, int n, const char *restrict input, int input_len, int *restrict pos)
{
    double __x = 0.0;
    double __fg = 1.0;
    int p = *pos;

    char __c = (p < input_len) ? input[p++] : (char)0;

    while (__c != 0) {
        unsigned char uc = (unsigned char)__c;
        int is_d = ((unsigned)(uc - (unsigned char)'0') < 10u);
        if (is_d || __c == '-') break;
        __c = (p < input_len) ? input[p++] : (char)0;
    }

    if (__c == '-') {
        __fg = -1.0;
        __c = (p < input_len) ? input[p++] : (char)0;
    }

    while (__c != 0) {
        unsigned char uc = (unsigned char)__c;
        if ((unsigned)(uc - (unsigned char)'0') >= 10u) break;
        __x = __x * 10.0 + (double)(__c - '0');
        __c = (p < input_len) ? input[p++] : (char)0;
    }

    *pos = p;

    float scale = (float)(__fg * __x);

    if (n <= 0) {
        return;
    }

    size_t idx = 0;
    size_t nn = (size_t)n;
    while (idx < nn) {
        size_t vl = __riscv_vsetvl_e32m1(nn - idx);
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vl);
        __riscv_vse32_v_f32m1(out + idx, vout, vl);
        idx += vl;
    }
}
