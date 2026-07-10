/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0024
 * Dataset record id: seed_026_codenet_snippet_2133ca0d4b5072e0
 * sample_id: seed_026_codenet_snippet_2133ca0d4b5072e0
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
int seed_fn_026_codenet_snip(const _Float16 *restrict v, int N, int A, int *restrict left_out, int *restrict right_out) {
    if (N <= 0 || A <= 0 || A > N) {
        if (left_out) {
            *left_out = -1;
        }
        if (right_out) {
            *right_out = -1;
        }
        return 0;
    }
    float target = (float)v[A - 1];
    int num_vA = 0;
    for (int i = 0; i < N; i++) {
        float x = (float)v[i];
        if (x == target) {
            num_vA++;
        }
    }
    int left = 0;
    while (left < N) {
        float x = (float)v[left];
        if (x == target) {
            break;
        }
        left++;
    }
    int right = N - 1;
    while (right >= 0) {
        float x = (float)v[right];
        if (x == target) {
            break;
        }
        right--;
    }
    if (left_out) {
        *left_out = left;
    }
    if (right_out) {
        *right_out = right;
    }
    return num_vA;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_026_codenet_snip(const _Float16 *restrict v, int N, int A, int *restrict left_out, int *restrict right_out) {
    if (N <= 0 || A <= 0 || A > N) {
        if (left_out) {
            *left_out = -1;
        }
        if (right_out) {
            *right_out = -1;
        }
        return 0;
    }
    float target = (float)v[A - 1];
    size_t n = (size_t)N;

    // Count matches using a vector accumulator; reduce once after the loop.
    size_t vlmax = __riscv_vsetvl_e16m4(n);
    vuint32m8_t vcnt = __riscv_vmv_v_x_u32m8(0, vlmax);
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m4(n - i);
        vfloat16m4_t vh = __riscv_vle16_v_f16m4(v + i, vl);
        vfloat32m8_t vf = __riscv_vfwcvt_f_f_v_f32m8(vh, vl);
        vbool4_t m = __riscv_vmfeq_vf_f32m8_b4(vf, target, vl);
        vuint32m8_t inc = __riscv_vmerge_vvm_u32m8(__riscv_vmv_v_x_u32m8(0, vl), __riscv_vmv_v_x_u32m8(1, vl), m, vl);
        vcnt = __riscv_vadd_vv_u32m8(vcnt, inc, vl);
        i += vl;
    }
    vuint32m1_t red = __riscv_vredsum_vs_u32m8_u32m1(vcnt, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    int num_vA = (int)__riscv_vmv_x_s_u32m1_u32(red);

    int left = N;
    for (size_t i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m4(n - i);
        vfloat16m4_t vh = __riscv_vle16_v_f16m4(v + i, vl);
        vfloat32m8_t vf = __riscv_vfwcvt_f_f_v_f32m8(vh, vl);
        vbool4_t m = __riscv_vmfeq_vf_f32m8_b4(vf, target, vl);
        long pos = __riscv_vfirst_m_b4(m, vl);
        if (pos >= 0) {
            left = (int)(i + (size_t)pos);
            break;
        }
        i += vl;
    }
    int right = N - 1;
    while (right >= 0) {
        float x = (float)v[right];
        if (x == target) {
            break;
        }
        right--;
    }
    if (left_out) {
        *left_out = left;
    }
    if (right_out) {
        *right_out = right;
    }
    return num_vA;
}
