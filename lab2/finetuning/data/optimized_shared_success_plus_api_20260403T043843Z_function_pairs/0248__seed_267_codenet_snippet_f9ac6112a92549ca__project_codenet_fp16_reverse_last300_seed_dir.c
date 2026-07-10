/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0248
 * Dataset record id: seed_267_codenet_snippet_f9ac6112a92549ca
 * sample_id: seed_267_codenet_snippet_f9ac6112a92549ca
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
int seed_fn_267_codenet_snip(const _Float16 *restrict in, int precision, int *restrict digits_out) {
    int sta[21];
    int p = 0;
    if (precision < 0) {
        precision = 0;
    }
    if (precision > 20) {
        precision = 20;
    }
    int y = (int)((float)in[0]);
    for (; p < precision; y /= 10) {
        sta[++p] = y % 10;
    }
    int packed = 0;
    for (int i = p; i >= 1; i--) {
        int d = sta[i];
        packed = packed * 10 + d;
        if (digits_out) {
            digits_out[p - i] = d;
        }
    }
    return packed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_267_codenet_snip(const _Float16 *restrict in, int precision, int *restrict digits_out) {
    if (precision < 0) {
        precision = 0;
    }
    if (precision > 20) {
        precision = 20;
    }
    const int p = precision;
    if (p == 0) {
        return 0;
    }
    int y = (int)((float)in[0]);

    static const int div_desc[20] = {
        100000, 100000, 100000, 100000, 100000, 100000, 100000, 100000, 100000, 100000,
        100000, 100000, 100000, 100000, 100000, 10000, 1000, 100, 10, 1,
    };
    static const int weight_desc[20] = {
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 10000, 1000, 100, 10, 1,
    };

    const int *div_ptr = div_desc + (20 - p);
    const int *weight_ptr = weight_desc + (20 - p);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)p);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t idx = 0; idx < (size_t)p;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)p - idx);
        vint32m1_t vdiv = __riscv_vle32_v_i32m1(div_ptr + idx, vl);
        vint32m1_t vweight = __riscv_vle32_v_i32m1(weight_ptr + idx, vl);
        vint32m1_t vy = __riscv_vmv_v_x_i32m1(y, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vy, vdiv, vl);
        vint32m1_t vdig = __riscv_vrem_vx_i32m1(vq, 10, vl);

        if (digits_out) {
            __riscv_vse32_v_i32m1(digits_out + idx, vdig, vl);
        }

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vweight, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vprod, vl);

        idx += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
