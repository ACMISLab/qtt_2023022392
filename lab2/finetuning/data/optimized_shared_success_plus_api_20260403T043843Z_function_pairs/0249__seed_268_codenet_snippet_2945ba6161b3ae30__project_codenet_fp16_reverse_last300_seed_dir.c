/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0249
 * Dataset record id: seed_268_codenet_snippet_2945ba6161b3ae30
 * sample_id: seed_268_codenet_snippet_2945ba6161b3ae30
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
double seed_fn_268_codenet_snip(const _Float16 *restrict in, int precision) {
    if (precision < 0) {
        precision = 0;
    }
    if (precision > 20) {
        precision = 20;
    }
    float res_f = (float)in[0];
    int y = (int)((float)in[1]);
    double out = (double)((long long)res_f);
    if (precision) {
        int sta[21];
        int p = 0;
        for (; p < precision; y /= 10) {
            sta[++p] = y % 10;
        }
        double scale = 0.1;
        for (int i = p; i >= 1; i--) {
            out += (double)sta[i] * scale;
            scale *= 0.1;
        }
    }
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_268_codenet_snip(const _Float16 *restrict in, int precision) {
    if (precision < 0) {
        precision = 0;
    }
    if (precision > 20) {
        precision = 20;
    }
    float res_f = (float)in[0];
    int y = (int)((float)in[1]);
    double out = (double)((long long)res_f);
    const int p = precision;
    if (p) {
        double weights[20];
        double scale = 0.1;
        for (int i = 0; i < p; i++) {
            weights[i] = scale;
            scale *= 0.1;
        }

        static const int div_desc[20] = {
            100000, 100000, 100000, 100000, 100000, 100000, 100000, 100000, 100000, 100000,
            100000, 100000, 100000, 100000, 100000, 10000, 1000, 100, 10, 1,
        };
        const int *div_ptr = div_desc + (20 - p);

        size_t vlmax = __riscv_vsetvl_e32mf2((size_t)p);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (size_t idx = 0; idx < (size_t)p;) {
            size_t vl = __riscv_vsetvl_e32mf2((size_t)p - idx);
            vint32mf2_t vdiv = __riscv_vle32_v_i32mf2(div_ptr + idx, vl);
            vint32mf2_t vy = __riscv_vmv_v_x_i32mf2(y, vl);
            vint32mf2_t vq = __riscv_vdiv_vv_i32mf2(vy, vdiv, vl);
            vint32mf2_t vdig = __riscv_vrem_vx_i32mf2(vq, 10, vl);

            vfloat64m1_t vdig_f = __riscv_vfwcvt_f_x_v_f64m1(vdig, vl);
            vfloat64m1_t vw = __riscv_vle64_v_f64m1(weights + idx, vl);
            vfloat64m1_t vprod = __riscv_vfmul_vv_f64m1(vdig_f, vw, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vprod, vl);

            idx += vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        out += __riscv_vfmv_f_s_f64m1_f64(vsum);
    }
    return out;
}
