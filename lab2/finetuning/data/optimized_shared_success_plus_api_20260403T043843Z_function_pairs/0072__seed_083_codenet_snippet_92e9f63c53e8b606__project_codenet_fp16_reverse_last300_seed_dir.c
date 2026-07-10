/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0072
 * Dataset record id: seed_083_codenet_snippet_92e9f63c53e8b606
 * sample_id: seed_083_codenet_snippet_92e9f63c53e8b606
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
float seed_fn_083_codenet_snip(const _Float16 *restrict in, int idx) {
    float xf = (float)in[idx];
    long long x = (long long)xf;
    long long t = x;
    if (t < 0) t = -t;
    int res = 0;
    if (t == 0) {
        res = 0;
    } else {
        while (t > 0) {
            res += (int)(t % 10);
            t /= 10;
        }
    }
    if (x == 0) return 0.0f;
    return (float)res / (float)x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_083_codenet_snip(const _Float16 *restrict in, int idx) {
    float xf = (float)in[idx];
    int x = (int)xf;
    int t = x;
    if (t < 0) t = -t;

    const unsigned short pow10[5] = {1u, 10u, 100u, 1000u, 10000u};
    size_t vl = __riscv_vsetvl_e16m1(5);
    vuint16m1_t vpow = __riscv_vle16_v_u16m1(pow10, vl);
    vuint16m1_t vt = __riscv_vmv_v_x_u16m1((unsigned short)t, vl);
    vuint16m1_t q = __riscv_vdivu_vv_u16m1(vt, vpow, vl);
    vuint16m1_t digits = __riscv_vremu_vx_u16m1(q, 10, vl);

    vuint16m1_t red = __riscv_vredsum_vs_u16m1_u16m1(digits, __riscv_vmv_v_x_u16m1(0, 1), vl);
    int res = (int)__riscv_vmv_x_s_u16m1_u16(red);

    if (x == 0) return 0.0f;
    return (float)res / (float)x;
}
