/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1981
 * Dataset record id: teacher::codenet_479f7d3cba9cf5ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_479f7d3cba9cf5ea_simple_seed
 * split: train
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
int cnt(int R, int C, const int *f, const int *flag) {
    int res = 0;
    for (int i = 0; i < C; i++) {
        int tmp = 0;
        for (int j = 0; j < R; j++) {
            if (((f[j * C + i] != 0) != (flag[j] != 0))) {
                tmp++;
            }
        }
        res += (tmp > (R - tmp)) ? tmp : (R - tmp);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cnt(int R, int C, const int *f, const int *flag)
{
    if (R <= 0 || C <= 0) return 0;

    int res = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)C * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)R);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < C; i++) {
        vint32m1_t vacc = vzero;

        for (int j = 0; j < R; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(R - j));

            vint32m1_t vf = __riscv_vlse32_v_i32m1(
                (const int32_t *)(f + (ptrdiff_t)j * (ptrdiff_t)C + (ptrdiff_t)i),
                byte_stride,
                vl
            );

            vint32m1_t vflag = __riscv_vle32_v_i32m1((const int32_t *)(flag + j), vl);

            vbool32_t mf = __riscv_vmsne_vx_i32m1_b32(vf, 0, vl);
            vbool32_t mflag = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
            vint32m1_t vf_nz = __riscv_vmerge_vxm_i32m1(vzero, 1, mf, vl);
            vint32m1_t vflag_nz = __riscv_vmerge_vxm_i32m1(vzero, 1, mflag, vl);
            vint32m1_t vmism = __riscv_vxor_vv_i32m1(vf_nz, vflag_nz, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmism, vl);

            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        int tmp = (int)__riscv_vmv_x_s_i32m1_i32(red);

        int other = R - tmp;
        res += (tmp > other) ? tmp : other;
    }

    return res;
}
