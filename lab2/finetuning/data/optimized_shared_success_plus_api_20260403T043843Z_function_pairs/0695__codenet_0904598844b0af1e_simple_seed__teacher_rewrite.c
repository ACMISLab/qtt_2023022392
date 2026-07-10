/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0695
 * Dataset record id: teacher::codenet_0904598844b0af1e_simple_seed::grounded_direct_v1
 * sample_id: codenet_0904598844b0af1e_simple_seed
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
int count_senbei(int senbei, int R) {
    int res = 0;
    int *p = &senbei;

    for (int i = 0; i < R; ++i) {
        res += p[0] & 1;
        p[0] >>= 1;
    }

    return res > (R - res) ? res : (R - res);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_senbei(int senbei, int R)
{
    if (R <= 0) {
        return 0;
    }

    int original_senbei = senbei;
    int rbits = R;
    if (rbits > 32) rbits = 32;

    uint32_t u = (uint32_t)senbei;

    size_t idx = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)rbits);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vl);

    while (idx < (size_t)rbits) {
        vl = __riscv_vsetvl_e32m1((size_t)rbits - idx);
        vuint32m1_t vshift = __riscv_vid_v_u32m1(vl);
        if (idx) {
            vshift = __riscv_vadd_vx_u32m1(vshift, (uint32_t)idx, vl);
        }

        vuint32m1_t vu = __riscv_vmv_v_x_u32m1(u, vl);
        vuint32m1_t vbits = __riscv_vand_vx_u32m1(__riscv_vsrl_vv_u32m1(vu, vshift, vl), 1u, vl);
        vacc = __riscv_vadd_vv_u32m1_tu(vacc, vacc, vbits, vl);
        idx += vl;
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, vl1);
    vl = __riscv_vsetvl_e32m1((size_t)rbits);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vl);
    uint32_t sum_out;
    __riscv_vse32_v_u32m1(&sum_out, vsum, vl1);

    int res = (int)sum_out;
    if (R > 32 && original_senbei < 0) {
        res += (R - 32);
    }

    int other = R - res;
    return res > other ? res : other;
}
