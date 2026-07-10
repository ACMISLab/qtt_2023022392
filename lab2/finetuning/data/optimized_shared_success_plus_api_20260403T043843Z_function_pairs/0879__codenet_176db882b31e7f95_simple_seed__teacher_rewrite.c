/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0879
 * Dataset record id: teacher::codenet_176db882b31e7f95_simple_seed::grounded_direct_v1
 * sample_id: codenet_176db882b31e7f95_simple_seed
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
int accumulate_and_clear_equal5(int n, int tile[restrict static 5][n]) {
    int re = 0;
    for (int i = 0; i < n; ++i) {
        int v0 = tile[0][i];
        if ((v0 == tile[1][i]) &&
            (v0 == tile[2][i]) &&
            (v0 == tile[3][i]) &&
            (v0 == tile[4][i])) {
            re += tile[0][i] + tile[1][i] + tile[2][i] + tile[3][i] + tile[4][i];
            tile[0][i] = 0;
            tile[1][i] = 0;
            tile[2][i] = 0;
            tile[3][i] = 0;
            tile[4][i] = 0;
        }
    }
    return re;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_and_clear_equal5(int n, int tile[restrict static 5][n]) {
    if (n <= 0) {
        return 0;
    }

    int *t0 = tile[0];
    int *t1 = tile[1];
    int *t2 = tile[2];
    int *t3 = tile[3];
    int *t4 = tile[4];

    int i = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);

    const vint32m1_t vzeros = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzeros;

    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(t0 + i), vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(t1 + i), vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(t2 + i), vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(t3 + i), vl);
        vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)(t4 + i), vl);

        vbool32_t m01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t m02 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
        vbool32_t m03 = __riscv_vmseq_vv_i32m1_b32(v0, v3, vl);
        vbool32_t m04 = __riscv_vmseq_vv_i32m1_b32(v0, v4, vl);

        vbool32_t meq = __riscv_vmand_mm_b32(m01, m02, vl);
        meq = __riscv_vmand_mm_b32(meq, m03, vl);
        meq = __riscv_vmand_mm_b32(meq, m04, vl);

        vint32m1_t vsum = __riscv_vmul_vx_i32m1(v0, 5, vl);
        vint32m1_t vsum_masked = __riscv_vmerge_vvm_i32m1(vzeros, vsum, meq, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsum_masked, vl);

        v0 = __riscv_vmerge_vxm_i32m1(v0, 0, meq, vl);
        v1 = __riscv_vmerge_vxm_i32m1(v1, 0, meq, vl);
        v2 = __riscv_vmerge_vxm_i32m1(v2, 0, meq, vl);
        v3 = __riscv_vmerge_vxm_i32m1(v3, 0, meq, vl);
        v4 = __riscv_vmerge_vxm_i32m1(v4, 0, meq, vl);

        __riscv_vse32_v_i32m1((int32_t *)(t0 + i), v0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t1 + i), v1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t2 + i), v2, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t3 + i), v3, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t4 + i), v4, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzeros, vl);
    int re = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n; ++i) {
        int v0 = t0[i];
        if (v0 == t1[i] && v0 == t2[i] && v0 == t3[i] && v0 == t4[i]) {
            re += v0 + t1[i] + t2[i] + t3[i] + t4[i];
            t0[i] = 0;
            t1[i] = 0;
            t2[i] = 0;
            t3[i] = 0;
            t4[i] = 0;
        }
    }

    return re;
}
