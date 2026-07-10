/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0013
 * Dataset record id: seed_014_codenet_snippet_7094957dfc9de866
 * sample_id: seed_014_codenet_snippet_7094957dfc9de866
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
void seed_fn_014_codenet_snip(const _Float16 *restrict text, int len, float *restrict out)
{
    float x = 0.0f;
    float fg = 1.0f;
    int p = 0;
    while (p < len) {
        float c = (float)text[p];
        if ((c >= 48.0f && c <= 57.0f) || c == 45.0f) {
            break;
        }
        ++p;
    }
    if (p < len) {
        float c = (float)text[p];
        if (c == 45.0f) {
            fg = -1.0f;
            ++p;
        }
    }
    while (p < len) {
        float c = (float)text[p];
        if (c < 48.0f || c > 57.0f) {
            break;
        }
        x = x * 10.0f + (c - 48.0f);
        ++p;
    }
    if (p < len) {
        float c = (float)text[p];
        if (c == 46.0f) {
            ++p;
            float t = 0.1f;
            while (p < len) {
                float d = (float)text[p];
                if (d < 48.0f || d > 57.0f) {
                    break;
                }
                x = x + (d - 48.0f) * t;
                t = t * 0.1f;
                ++p;
            }
        }
    }
    out[0] = x * fg;
    out[1] = (float)p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_014_codenet_snip(const _Float16 *restrict text, int len, float *restrict out)
{
    float x = 0.0f;
    float fg = 1.0f;
    int p = 0;
    while (p < len) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(len - p));

        vfloat16m1_t t16 = __riscv_vle16_v_f16m1(&text[p], vl);
        vfloat32m2_t c = __riscv_vfwcvt_f_f_v_f32m2(t16, vl);

        vbool16_t ge48 = __riscv_vmfge_vf_f32m2_b16(c, 48.0f, vl);
        vbool16_t le57 = __riscv_vmfle_vf_f32m2_b16(c, 57.0f, vl);
        vbool16_t isdigit = __riscv_vmand_mm_b16(ge48, le57, vl);
        vbool16_t isminus = __riscv_vmfeq_vf_f32m2_b16(c, 45.0f, vl);
        vbool16_t match = __riscv_vmor_mm_b16(isdigit, isminus, vl);

        long first = __riscv_vfirst_m_b16(match, vl);
        if (first >= 0) {
            p += (int)first;
            break;
        }
        p += (int)vl;
    }
    if (p < len) {
        float c = (float)text[p];
        if (c == 45.0f) {
            fg = -1.0f;
            ++p;
        }
    }
    while (p < len) {
        float c = (float)text[p];
        if (c < 48.0f || c > 57.0f) {
            break;
        }
        x = x * 10.0f + (c - 48.0f);
        ++p;
    }
    if (p < len) {
        float c = (float)text[p];
        if (c == 46.0f) {
            ++p;
            float t = 0.1f;
            while (p < len) {
                float d = (float)text[p];
                if (d < 48.0f || d > 57.0f) {
                    break;
                }
                x = x + (d - 48.0f) * t;
                t = t * 0.1f;
                ++p;
            }
        }
    }
    out[0] = x * fg;
    out[1] = (float)p;
}
