/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0003
 * Dataset record id: seed_003_codenet_snippet_55ebe934b83e404b
 * sample_id: seed_003_codenet_snippet_55ebe934b83e404b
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
float seed_fn_003_codenet_snip(const _Float16 *restrict in, int n) {
    float x = 0.0f;
    float fg = 1.0f;
    int i = 0;
    int c = 0;
    if (n <= 0) return 0.0f;
    c = (int)((float)in[i]);
    while (i < n && !((c >= '0' && c <= '9') || c == '-')) {
        i++;
        if (i < n) c = (int)((float)in[i]);
    }
    if (i >= n) return 0.0f;
    if (c == '-') {
        fg = -1.0f;
        i++;
        if (i >= n) return 0.0f;
        c = (int)((float)in[i]);
    }
    while (i < n) {
        float v = (float)in[i];
        c = (int)v;
        if (c >= '0' && c <= '9') {
            x = x * 10.0f + (float)(c - '0');
            i++;
        } else {
            break;
        }
    }
    if (i >= n || c != '.') {
        x = x * fg;
        return x;
    }
    i++;
    while (i < n) {
        c = (int)((float)in[i]);
        if (c >= '0' && c <= '9') break;
        i++;
    }
    {
        float t = 0.1f;
        while (i < n) {
            c = (int)((float)in[i]);
            if (c < '0' || c > '9') break;
            x = x + (float)(c - '0') * t;
            t = t * 0.1f;
            i++;
        }
    }
    x = x * fg;
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_003_codenet_snip(const _Float16 *restrict in, int n) {
    float x = 0.0f;
    float fg = 1.0f;
    int i = 0;
    int c = 0;
    if (n <= 0) return 0.0f;
    {
        int j = i;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)(n - j));
            vfloat16m1_t v = __riscv_vle16_v_f16m1(in + j, vl);
            vbool16_t ge0 = __riscv_vmfge_vf_f16m1_b16(v, (_Float16)'0', vl);
            vbool16_t le9 = __riscv_vmfle_vf_f16m1_b16(v, (_Float16)'9', vl);
            vbool16_t digit = __riscv_vmand_mm_b16(ge0, le9, vl);
            vbool16_t minus = __riscv_vmfeq_vf_f16m1_b16(v, (_Float16)'-', vl);
            vbool16_t hit = __riscv_vmor_mm_b16(digit, minus, vl);
            long pos = __riscv_vfirst_m_b16(hit, vl);
            if (pos >= 0) {
                j += (int)pos;
                break;
            }
            j += (int)vl;
        }
        i = j;
        if (i >= n) return 0.0f;
        c = (int)((float)in[i]);
    }
    if (i >= n) return 0.0f;
    if (c == '-') {
        fg = -1.0f;
        i++;
        if (i >= n) return 0.0f;
        c = (int)((float)in[i]);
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
            c = (int)((float)in[i]);
            x = x * 10.0f + (float)(c - '0');
        }
        if (i < n) c = (int)((float)in[i]);
    }
    if (i >= n || c != '.') {
        x = x * fg;
        return x;
    }
    i++;
    if (i < n) {
        int j = i;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)(n - j));
            vfloat16m1_t v = __riscv_vle16_v_f16m1(in + j, vl);
            vbool16_t ge0 = __riscv_vmfge_vf_f16m1_b16(v, (_Float16)'0', vl);
            vbool16_t le9 = __riscv_vmfle_vf_f16m1_b16(v, (_Float16)'9', vl);
            vbool16_t digit = __riscv_vmand_mm_b16(ge0, le9, vl);
            long pos = __riscv_vfirst_m_b16(digit, vl);
            if (pos >= 0) {
                j += (int)pos;
                break;
            }
            j += (int)vl;
        }
        i = j;
    }
    {
        float t = 0.1f;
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
            c = (int)((float)in[i]);
            x = x + (float)(c - '0') * t;
            t = t * 0.1f;
        }
    }
    x = x * fg;
    return x;
}
