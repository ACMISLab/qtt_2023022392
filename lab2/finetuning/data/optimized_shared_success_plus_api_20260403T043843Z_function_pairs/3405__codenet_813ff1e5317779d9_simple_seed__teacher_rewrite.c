/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3405
 * Dataset record id: teacher::codenet_813ff1e5317779d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_813ff1e5317779d9_simple_seed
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
int best_column_parity_sum(int R, int C, int S, const int *t) {
    int total = 0;
    for (int i = 0; i < C; ++i) {
        int rCnt = 0;
        for (int j = 0; j < R; ++j) {
            if ((((S >> j) & 1) + t[j * C + i] + 1) % 2 == 0) {
                ++rCnt;
            }
        }
        int nrCnt = R - rCnt;
        total += (rCnt > nrCnt) ? rCnt : nrCnt;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_column_parity_sum(int R, int C, int S, const int *t)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= C; i += (int)vlmax) {
        const size_t vl = vlmax;
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            const int32_t *rowp =
                (const int32_t *)(t + (int64_t)j * (int64_t)C + i);
            vint32m1_t vx = __riscv_vle32_v_i32m1(rowp, vl);
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
            const int32_t b = (int32_t)((S >> j) & 1);
            vint32m1_t vp = __riscv_vxor_vx_i32m1(vlsb, b, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vp, vl);
        }

        vint32m1_t vnr = __riscv_vrsub_vx_i32m1(vcnt, R, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vcnt, vnr, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vbest, vl);
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
    if (vl) {
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
        for (int j = 0; j < R; ++j) {
            const int32_t *rowp =
                (const int32_t *)(t + (int64_t)j * (int64_t)C + i);
            vint32m1_t vx = __riscv_vle32_v_i32m1(rowp, vl);
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
            const int32_t b = (int32_t)((S >> j) & 1);
            vint32m1_t vp = __riscv_vxor_vx_i32m1(vlsb, b, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vp, vl);
        }

        vint32m1_t vnr = __riscv_vrsub_vx_i32m1(vcnt, R, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vcnt, vnr, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vbest, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
