/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0774
 * Dataset record id: teacher::codenet_0f6befe625491865_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f6befe625491865_simple_seed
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
int column_majority_sum(int R, int C, const int senbei[R][C]) {
    int ans = 0;
    for (int i = 0; i < C; i++) {
        int num = 0;
        for (int j = 0; j < R; j++) {
            if (senbei[j][i]) {
                num++;
            }
        }
        ans += (num > (R - num)) ? num : (R - num);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(int R, int C, const int senbei[R][C])
{
    if (R <= 0 || C <= 0) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int ans_scalar = 0;

    int i = 0;
    for (; i + (int)vlmax <= C; i += (int)vlmax) {
        vint32m1_t vcnt = vzero;
        for (int j = 0; j < R; j++) {
            vint32m1_t vrow =
                __riscv_vle32_v_i32m1((const int32_t *)&senbei[j][i], vlmax);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vlmax);
            vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vlmax);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vone, vlmax);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vlmax);
        vint32m1_t vother =
            __riscv_vadd_vv_i32m1(vR, __riscv_vmul_vx_i32m1(vcnt, -1, vlmax), vlmax);
        vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vcnt, vother, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmaxv, vlmax);
    }

    for (; i < C; i++) {
        int num = 0;
        for (int j = 0; j < R; j++) {
            if (senbei[j][i]) num++;
        }
        int other = R - num;
        ans_scalar += (num > other) ? num : other;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum_vec = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum_vec, vsum, vl1);
    return ans_scalar + (int)sum_vec;
}
