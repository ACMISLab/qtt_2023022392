/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7235
 * Dataset record id: teacher::codenet_08e86ebf4b80cee2_simple_seed::grounded_direct_v1
 * sample_id: codenet_08e86ebf4b80cee2_simple_seed
 * split: test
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
_Bool isStoneDrop(const int stone[restrict static 10][5]) {
    int drop = 0;
    for (int i = 0; i < 5; ++i) {
        int seen_zero = 0;
        for (int j = 0; j < 10; ++j) {
            int nz = (stone[j][i] != 0);
            drop |= seen_zero & nz;
            seen_zero |= (nz == 0);
        }
    }
    return (_Bool)drop;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isStoneDrop(const int stone[restrict static 10][5])
{
    size_t vl = __riscv_vsetvl_e32m1(5);

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vseen0 = v0;
    vint32m1_t vdrop = v0;

    for (int j = 0; j < 10; ++j) {
        const int32_t *rowp = (const int32_t *)&stone[j][0];
        vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);

        vbool32_t nzm = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vnz = __riscv_vmerge_vxm_i32m1(v0, 1, nzm, vl);

        vint32m1_t vtrig = __riscv_vand_vv_i32m1(vseen0, vnz, vl);
        vdrop = __riscv_vor_vv_i32m1(vdrop, vtrig, vl);

        vbool32_t zm = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vz = __riscv_vmerge_vxm_i32m1(v0, 1, zm, vl);
        vseen0 = __riscv_vor_vv_i32m1(vseen0, vz, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vdrop, v0, vl);
    int32_t sum;
    __riscv_vse32_v_i32m1(&sum, vsum, 1);

    return (_Bool)(sum != 0);
}
