/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0272
 * Dataset record id: seed_291_codenet_snippet_fd9b4344f5da8799
 * sample_id: seed_291_codenet_snippet_fd9b4344f5da8799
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
void seed_fn_291_codenet_snip(int n, int *restrict arr, const _Float16 *restrict in) {
    for (int i = 0; i <= n; ++i) {
        arr[i] = 1;
    }
    for (int i = 2; i * i <= n; ++i) {
        float flag = (float)in[i];
        if (arr[i] == 1 || flag != flag) {
            for (int j = 0; i * (j + 2) <= n; ++j) {
                int idx = i * (j + 2);
                float vv = (float)in[idx];
                arr[idx] = i + (vv > 0.5f ? 1 : 0);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_291_codenet_snip(int n, int *restrict arr, const _Float16 *restrict in) {
    if (n < 0) {
        return;
    }

    size_t len = (size_t)n + 1;
    size_t off = 0;
    while (off < len) {
        size_t vl = __riscv_vsetvl_e32m1(len - off);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(arr + off, vone, vl);
        off += vl;
    }

    for (int i = 2; i * i <= n; ++i) {
        float flag = (float)in[i];
        if (arr[i] == 1 || flag != flag) {
            int max_mult = n / i;
            int mult = 2;
            ptrdiff_t stride_in = (ptrdiff_t)i * (ptrdiff_t)sizeof(_Float16);
            ptrdiff_t stride_arr = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

            while (mult <= max_mult) {
                size_t remaining = (size_t)(max_mult - mult + 1);
                size_t vl = __riscv_vsetvl_e16mf2(remaining);

                const _Float16 *p_in = in + (size_t)i * (size_t)mult;
                vfloat16mf2_t vin16 = __riscv_vlse16_v_f16mf2(p_in, stride_in, vl);
                vfloat32m1_t vin32 = __riscv_vfwcvt_f_f_v_f32m1(vin16, vl);
                vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(vin32, 0.5f, vl);

                vint32m1_t vout = __riscv_vmv_v_x_i32m1(i, vl);
                vout = __riscv_vadd_vx_i32m1_m(m, vout, 1, vl);

                int *p_arr = arr + (size_t)i * (size_t)mult;
                __riscv_vsse32_v_i32m1(p_arr, stride_arr, vout, vl);

                mult += (int)vl;
            }
        }
    }
}
