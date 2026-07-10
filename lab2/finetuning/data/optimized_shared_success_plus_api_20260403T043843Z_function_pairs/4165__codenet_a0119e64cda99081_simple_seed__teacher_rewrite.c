/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4165
 * Dataset record id: teacher::codenet_a0119e64cda99081_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0119e64cda99081_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int min_compose_number(int *restrict y, int l) {
    int ato = 0;
    int scale = 1;

    for (int k = 1; k < l; ++k) {
        scale *= 10;
    }

    for (int j = 0; j < l; ++j) {
        int i = y[0];
        int tmp = 0;

        for (int t = 0; t < l; ++t) {
            int take = (i >= y[t]);
            i = take ? y[t] : i;
            tmp = take ? t : tmp;
        }

        y[tmp] = 9;
        ato += i * scale;
        scale /= 10;
    }

    return ato;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_compose_number(int *restrict y, int l)
{
    int ato = 0;
    int scale = 1;

    for (int k = 1; k < l; ++k) {
        scale *= 10;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    const vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
    const vuint32m1_t vzero_idx = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int j = 0; j < l; ++j) {
        vint32m1_t vmin = vmax_init;
        for (int t = 0; t < l;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - t));
            vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + t), vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, vy, vl);
            t += (int)vl;
        }

        vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmax_init, vlmax);
        int minv = __riscv_vmv_x_s_i32m1_i32(vmin_red);

        vuint32m1_t vmax_idx = vzero_idx;
        for (int t = 0; t < l;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - t));
            vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + t), vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vy, minv, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            vuint32m1_t vsel = __riscv_vmerge_vvm_u32m1(vzero_idx, vidx, meq, vl);
            vmax_idx = __riscv_vmaxu_vv_u32m1(vmax_idx, vsel, vl);

            t += (int)vl;
        }

        vuint32m1_t vmax_red = __riscv_vredmaxu_vs_u32m1_u32m1(vmax_idx, vzero_idx, vlmax);
        uint32_t minidx = __riscv_vmv_x_s_u32m1_u32(vmax_red);

        y[(int)minidx] = 9;
        ato += minv * scale;
        scale /= 10;
    }

    return ato;
}
