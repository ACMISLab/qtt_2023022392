/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6240
 * Dataset record id: teacher::codenet_c1b92771757864fa_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c1b92771757864fa_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int CountIsland(int w, int h, int c[][50]){
    int *p = &c[0][0];
    int n = w * h;
    int r = 0;
    for(int i = 0; i < n; ++i){
        r += (p[i] == 1);
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int CountIsland(int w, int h, int c[][50])
{
    int *p = &c[0][0];
    int n = w * h;
    if (n <= 0) return 0;

    const size_t nn = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < nn) {
        size_t rem = nn - i;
        if (rem >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vlmax);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            acc = __riscv_vadd_vx_i32m1_m(m, acc, 1, vlmax);
            i += vlmax;
        } else {
            vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(in_range, (const int32_t *)(p + i), vlmax);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            acc = __riscv_vadd_vx_i32m1_m(m, acc, 1, vlmax);
            i = nn;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
