/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0025
 * Dataset record id: seed_027_codenet_snippet_c0916b232696c8f9
 * sample_id: seed_027_codenet_snippet_c0916b232696c8f9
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
void seed_fn_027_codenet_snip(const _Float16 *restrict seed, float *restrict nCk) {
    for (int r = 0; r <= 50; r++) {
        for (int c = 0; c <= 50; c++) {
            nCk[r * 51 + c] = 0.0f;
        }
    }
    for (int k = 0; k <= 50; k++) {
        nCk[0 * 51 + k] = 1.0f;
        nCk[k * 51 + k] = 1.0f;
    }
    for (int k = 2; k <= 50; k++) {
        for (int n = 1; n < k; n++) {
            float a = nCk[(n - 1) * 51 + (k - 1)];
            float b = nCk[n * 51 + (k - 1)];
            float x = (float)seed[(n + k) % 51];
            nCk[n * 51 + k] = a + b + 0.001f * x;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_027_codenet_snip(const _Float16 *restrict seed, float *restrict nCk) {
    const size_t total = 51u * 51u;
    for (size_t i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m8(total - i);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(nCk + i, vz, vl);
        i += vl;
    }
    for (int k = 0; k <= 50; k++) {
        nCk[0 * 51 + k] = 1.0f;
        nCk[k * 51 + k] = 1.0f;
    }
    for (int k = 2; k <= 50; k++) {
        float *col_prev = nCk + (k - 1);
        float *col_cur = nCk + k;
        const ptrdiff_t stride = (ptrdiff_t)(51 * (int)sizeof(float));

        int n1 = k - 1;
        int nsplit = 50 - k;
        if (nsplit > n1) {
            nsplit = n1;
        }

        // Segment where (n + k) < 51: contiguous seed loads from seed + (n + k).
        for (int n = 1; n <= nsplit;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(nsplit - n + 1));
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(col_prev + (n - 1) * 51, stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(col_prev + n * 51, stride, vl);
            vfloat16m4_t vxh = __riscv_vle16_v_f16m4(seed + (n + k), vl);
            vfloat32m8_t vx = __riscv_vfwcvt_f_f_v_f32m8(vxh, vl);

            vfloat32m8_t vs = __riscv_vfadd_vv_f32m8(va, vb, vl);
            vfloat32m8_t vt = __riscv_vfmul_vf_f32m8(vx, 0.001f, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vs, vt, vl);
            __riscv_vsse32_v_f32m8(col_cur + n * 51, stride, vres, vl);
            n += (int)vl;
        }

        // Wrapped segment: (n + k) >= 51 => seed index is (n + k - 51), contiguous from 0.
        for (int n = nsplit + 1; n <= n1;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n1 - n + 1));
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(col_prev + (n - 1) * 51, stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(col_prev + n * 51, stride, vl);
            vfloat16m4_t vxh = __riscv_vle16_v_f16m4(seed + (n + k - 51), vl);
            vfloat32m8_t vx = __riscv_vfwcvt_f_f_v_f32m8(vxh, vl);

            vfloat32m8_t vs = __riscv_vfadd_vv_f32m8(va, vb, vl);
            vfloat32m8_t vt = __riscv_vfmul_vf_f32m8(vx, 0.001f, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vs, vt, vl);
            __riscv_vsse32_v_f32m8(col_cur + n * 51, stride, vres, vl);
            n += (int)vl;
        }
    }
}
