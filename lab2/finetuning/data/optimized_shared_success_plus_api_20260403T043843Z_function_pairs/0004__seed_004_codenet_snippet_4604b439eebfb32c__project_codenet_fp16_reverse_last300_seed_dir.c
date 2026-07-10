/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0004
 * Dataset record id: seed_004_codenet_snippet_4604b439eebfb32c
 * sample_id: seed_004_codenet_snippet_4604b439eebfb32c
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
float seed_fn_004_codenet_snip(const _Float16 *restrict in, int n) {
    float x = 0.0f;
    float tmp = 1.0f;
    int sign = 0;
    int i = 0;
    int ch = 0;
    if (n <= 0) return 0.0f;
    ch = (int)((float)in[i]);
    if (ch == '-') {
        sign = 1;
        i++;
        if (i >= n) return 0.0f;
        ch = (int)((float)in[i]);
    }
    for (; i < n; i++) {
        float v = (float)in[i];
        ch = (int)v;
        if (ch >= '0' && ch <= '9') {
            x = x * 10.0f + (float)(ch - '0');
        } else {
            break;
        }
    }
    if (i < n && ch == '.') {
        for (i = i + 1; i < n; i++) {
            ch = (int)((float)in[i]);
            if (ch >= '0' && ch <= '9') {
                tmp = tmp / 10.0f;
                x = x + tmp * (float)(ch - '0');
            } else {
                break;
            }
        }
    }
    if (sign) x = -x;
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_004_codenet_snip(const _Float16 *restrict in, int n) {
    float x = 0.0f;
    float tmp = 1.0f;
    int sign = 0;
    int i = 0;
    int ch = 0;
    if (n <= 0) return 0.0f;
    ch = (int)((float)in[i]);
    if (ch == '-') {
        sign = 1;
        i++;
        if (i >= n) return 0.0f;
        ch = (int)((float)in[i]);
    }
    if (i < n) {
        int j = i;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)(n - j));
            vfloat16m1_t v = __riscv_vle16_v_f16m1(in + j, vl);
            vbool16_t ge0 = __riscv_vmfge_vf_f16m1_b16(v, (_Float16)'0', vl);
            vbool16_t le9 = __riscv_vmfle_vf_f16m1_b16(v, (_Float16)'9', vl);
            vbool16_t digit = __riscv_vmand_mm_b16(ge0, le9, vl);
            vbool16_t not_digit = __riscv_vmnot_m_b16(digit, vl);
            long pos = __riscv_vfirst_m_b16(not_digit, vl);
            if (pos >= 0) {
                j += (int)pos;
                break;
            }
            j += (int)vl;
        }
        for (; i < j; i++) {
            ch = (int)((float)in[i]);
            x = x * 10.0f + (float)(ch - '0');
        }
        if (i < n) ch = (int)((float)in[i]);
    }
    if (i < n && ch == '.') {
        i++;
        if (i < n) {
            int j = i;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e16m1((size_t)(n - j));
                vfloat16m1_t v = __riscv_vle16_v_f16m1(in + j, vl);
                vbool16_t ge0 = __riscv_vmfge_vf_f16m1_b16(v, (_Float16)'0', vl);
                vbool16_t le9 = __riscv_vmfle_vf_f16m1_b16(v, (_Float16)'9', vl);
                vbool16_t digit = __riscv_vmand_mm_b16(ge0, le9, vl);
                vbool16_t not_digit = __riscv_vmnot_m_b16(digit, vl);
                long pos = __riscv_vfirst_m_b16(not_digit, vl);
                if (pos >= 0) {
                    j += (int)pos;
                    break;
                }
                j += (int)vl;
            }
            for (; i < j; i++) {
                ch = (int)((float)in[i]);
                tmp = tmp / 10.0f;
                x = x + tmp * (float)(ch - '0');
            }
        }
    }
    if (sign) x = -x;
    return x;
}
