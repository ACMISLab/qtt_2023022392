/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0256
 * Dataset record id: seed_275_codenet_snippet_e479c3a2ab7643d7
 * sample_id: seed_275_codenet_snippet_e479c3a2ab7643d7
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
int seed_fn_275_codenet_snip(long long n, const _Float16 *restrict in, char *restrict out, int out_cap)
{
    char t[27] = "zabcdefghijklmnopqrstuvwxy";
    int len = 0;
    while (n > 0 && len < out_cap) {
        float v = (float)in[len];
        long long keep = ((long long)v) % 26;
        if (keep < 0) {
            keep += 26;
        }
        long long x = (n + keep) % 26;
        out[len] = t[(int)x];
        n = (n + 25) / 26 - 1;
        len += 1;
    }
    for (int i = 0; i < len / 2; ++i) {
        char c = out[i];
        out[i] = out[len - 1 - i];
        out[len - 1 - i] = c;
    }
    if (len < out_cap) {
        out[len] = 0;
    }
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_275_codenet_snip(long long n, const _Float16 *restrict in, char *restrict out, int out_cap)
{
    char t[27] = "zabcdefghijklmnopqrstuvwxy";
    int len = 0;
    while (n > 0 && len < out_cap) {
        float v = (float)in[len];
        long long keep = ((long long)v) % 26;
        if (keep < 0) {
            keep += 26;
        }
        long long x = (n + keep) % 26;
        out[len] = t[(int)x];
        n = (n + 25) / 26 - 1;
        len += 1;
    }
    int half = len >> 1;
    for (int i = 0; i < half;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(half - i));
        uint8_t *front = (uint8_t *)out + i;
        uint8_t *back = (uint8_t *)out + (len - 1 - i);

        vuint8m1_t vfront = __riscv_vle8_v_u8m1(front, vl);
        vuint8m1_t vback = __riscv_vlse8_v_u8m1(back, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_u8m1(front, vback, vl);
        __riscv_vsse8_v_u8m1(back, (ptrdiff_t)-1, vfront, vl);

        i += (int)vl;
    }
    if (len < out_cap) {
        out[len] = 0;
    }
    return len;
}
