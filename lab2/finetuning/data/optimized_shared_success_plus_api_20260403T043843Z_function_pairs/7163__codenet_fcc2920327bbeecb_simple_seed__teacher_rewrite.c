/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7163
 * Dataset record id: teacher::codenet_fcc2920327bbeecb_simple_seed::grounded_direct_v1
 * sample_id: codenet_fcc2920327bbeecb_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sum_distance_for_hp(const int *f, const int *d, int h, int w, int hp, int n) {
    int num = 0;
    int idx = 0;
    int total = h * w;

    while (idx < total) {
        if (f[idx] == hp) {
            num += d[idx];
            if (hp == n) {
                break;
            }
        }
        ++idx;
    }

    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_distance_for_hp(const int *f, const int *d, int h, int w, int hp, int n)
{
    int total = h * w;

    if (hp == n) {
        for (int idx = 0; idx < total;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + idx), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vf, hp, vl);
            long pos = __riscv_vfirst_m_b32(m, vl);
            if (pos >= 0) {
                return d[idx + (int)pos];
            }
            idx += (int)vl;
        }
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + idx), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vf, hp, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + idx), vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vd, m, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vsel, vl);
        idx += (int)vl;
    }

    vint32m1_t vres =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
