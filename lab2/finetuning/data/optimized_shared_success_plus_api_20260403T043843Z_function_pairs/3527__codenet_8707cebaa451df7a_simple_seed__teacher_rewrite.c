/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3527
 * Dataset record id: teacher::codenet_8707cebaa451df7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_8707cebaa451df7a_simple_seed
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
int column_majority_score(const int *a, const int *flg, int R, int C) {
    int res = 0;
    for (int j = 0; j < C; ++j) {
        int mism = 0;
        int i = 0;
        while (i < R) {
            mism += ((flg[i] != 0) != (a[i * C + j] != 0));
            ++i;
        }
        res += (mism > (R - mism)) ? mism : (R - mism);
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_score(const int *a, const int *flg, int R, int C)
{
    if (R <= 0 || C <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)C);
    int step = (int)vlmax;

    vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vlmax);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vlmax);
    vint32m4_t vR = __riscv_vmv_v_x_i32m4(R, vlmax);

    int j = 0;
    for (; j + step <= C; j += step) {
        vint32m4_t vmism = vzero;
        for (int i = 0; i < R; ++i) {
            const int32_t *rowp = (const int32_t *)(a + (int64_t)i * (int64_t)C + j);
            vint32m4_t va = __riscv_vle32_v_i32m4(rowp, vlmax);

            vbool8_t m = __riscv_vmsne_vx_i32m4_b8(va, 0, vlmax);
            if (flg[i] != 0) {
                m = __riscv_vmnot_m_b8(m, vlmax);
            }

            vint32m4_t vadd1 = __riscv_vmerge_vxm_i32m4(vzero, 1, m, vlmax);
            vmism = __riscv_vadd_vv_i32m4(vmism, vadd1, vlmax);
        }

        vint32m4_t vother = __riscv_vsub_vv_i32m4(vR, vmism, vlmax);
        vint32m4_t vmax = __riscv_vmax_vv_i32m4(vmism, vother, vlmax);
        vsum = __riscv_vadd_vv_i32m4(vsum, vmax, vlmax);
    }

    int rem = C - j;
    if (rem > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)rem);
        vint32m4_t vmism = __riscv_vmv_v_x_i32m4(0, vl);
        for (int i = 0; i < R; ++i) {
            const int32_t *rowp = (const int32_t *)(a + (int64_t)i * (int64_t)C + j);
            vint32m4_t va = __riscv_vle32_v_i32m4(rowp, vl);

            vbool8_t m = __riscv_vmsne_vx_i32m4_b8(va, 0, vl);
            if (flg[i] != 0) {
                m = __riscv_vmnot_m_b8(m, vl);
            }

            vint32m4_t vadd1 = __riscv_vmerge_vxm_i32m4(vzero, 1, m, vl);
            vmism = __riscv_vadd_vv_i32m4(vmism, vadd1, vl);
        }

        vint32m4_t vRtail = __riscv_vmv_v_x_i32m4(R, vl);
        vint32m4_t vother = __riscv_vsub_vv_i32m4(vRtail, vmism, vl);
        vint32m4_t vmax = __riscv_vmax_vv_i32m4(vmism, vother, vl);
        vsum = __riscv_vadd_vv_i32m4(vsum, vmax, vl);
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vsum, vzero1, vlmax);
    int32_t res;
    __riscv_vse32_v_i32m1(&res, vred, 1);
    return (int)res;
}
