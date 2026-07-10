/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0081
 * Dataset record id: seed_092_codenet_snippet_21bb71825e96adf3
 * sample_id: seed_092_codenet_snippet_21bb71825e96adf3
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
double seed_fn_092_codenet_snip(const _Float16 *restrict in, int len, int n, int m) {
    if (n < m) {
        return 0.0;
    }

    double res = 1.0;
    if (m > n - m) {
        m = n - m;
    }

    for (int i = 0; i < m; i++) {
        int idx = (len > 0) ? (i % len) : 0;
        float w = (float)in[idx];
        double num = (double)(n - i) + 0.25 * (double)w;
        res = res * num / (double)(i + 1);
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_092_codenet_snip(const _Float16 *restrict in, int len, int n, int m) {
    if (n < m) {
        return 0.0;
    }

    double res = 1.0;
    if (m > n - m) {
        m = n - m;
    }

    size_t vl = __riscv_vsetvlmax_e64m1();
    for (int i = 0; i < m; i++) {
        int idx = (len > 0) ? (i % len) : 0;
        double w = (double)(float)in[idx];

        vfloat64m1_t vnum = __riscv_vfmv_v_f_f64m1((double)(n - i), vl);
        vnum = __riscv_vfadd_vf_f64m1(vnum, 0.25 * w, vl);
        double num = __riscv_vfmv_f_s_f64m1_f64(vnum);

        vfloat64m1_t vres = __riscv_vfmv_v_f_f64m1(res, vl);
        vres = __riscv_vfmul_vf_f64m1(vres, num, vl);
        vres = __riscv_vfdiv_vf_f64m1(vres, (double)(i + 1), vl);
        res = __riscv_vfmv_f_s_f64m1_f64(vres);
    }

    return res;
}
