/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0273
 * Dataset record id: seed_292_codenet_snippet_274434d4765193f9
 * sample_id: seed_292_codenet_snippet_274434d4765193f9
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
double seed_fn_292_codenet_snip(const _Float16 *restrict b, int a) {
    if (a <= 0) {
        return 0.0;
    }
    double sum = 0.0;
    double sq = 0.0;
    for (int i = 0; i < a; ++i) {
        float v = (float)b[i];
        sum += (double)v;
        sq += (double)v * (double)v;
    }
    double mean = sum / (double)a;
    return sq / (double)a - mean * mean;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_292_codenet_snip(const _Float16 *restrict b, int a) {
    if (a <= 0) {
        return 0.0;
    }

    size_t n = (size_t)a;
    size_t i = 0;

    size_t vlmax = __riscv_vsetvl_e16m1(n);
    vfloat64m4_t vsum_acc = __riscv_vfmv_v_f_f64m4(0.0, vlmax);
    vfloat64m4_t vsq_acc = __riscv_vfmv_v_f_f64m4(0.0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1(n - i);

        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(b + i, vl);
        vfloat32m2_t v32 = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);
        vfloat64m4_t v64 = __riscv_vfwcvt_f_f_v_f64m4(v32, vl);

        vsum_acc = __riscv_vfadd_vv_f64m4(vsum_acc, v64, vl);
        vfloat64m4_t v64sq = __riscv_vfmul_vv_f64m4(v64, v64, vl);
        vsq_acc = __riscv_vfadd_vv_f64m4(vsq_acc, v64sq, vl);

        i += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t sum_v = __riscv_vfredusum_vs_f64m4_f64m1(vsum_acc, vzero, vlmax);
    vfloat64m1_t sq_v = __riscv_vfredusum_vs_f64m4_f64m1(vsq_acc, vzero, vlmax);

    double sum = __riscv_vfmv_f_s_f64m1_f64(sum_v);
    double sq = __riscv_vfmv_f_s_f64m1_f64(sq_v);
    double mean = sum / (double)a;
    return sq / (double)a - mean * mean;
}
