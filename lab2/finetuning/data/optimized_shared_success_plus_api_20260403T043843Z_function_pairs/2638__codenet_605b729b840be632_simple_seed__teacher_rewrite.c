/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2638
 * Dataset record id: teacher::codenet_605b729b840be632_simple_seed::grounded_direct_v1
 * sample_id: codenet_605b729b840be632_simple_seed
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
int compute_column_flip_score(const int *FlagRow, const int *MapData, int R, int C) {
    int total = 0;
    for (int j = 0; j < C; ++j) {
        int curSum = 0;
        for (int i = 0; i < R; ++i) {
            if ((FlagRow[i] != 0) != (MapData[i * C + j] != 0)) {
                ++curSum;
            }
        }
        total += (curSum > (R - curSum)) ? curSum : (R - curSum);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_flip_score(const int *FlagRow, const int *MapData, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int total = 0;
    const int32_t *flag = (const int32_t *)FlagRow;
    const int32_t *map = (const int32_t *)MapData;
    ptrdiff_t row_stride = (ptrdiff_t)C * (ptrdiff_t)sizeof(int32_t);

    for (int j = 0; j < C; ++j) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)R);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        int tail_sum = 0;

        int i = 0;
        int step = (int)vlmax;
        for (; i + step <= R; i += step) {
            size_t vl = __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vflag = __riscv_vle32_v_i32m1(flag + i, vl);
            vint32m1_t vmap = __riscv_vlse32_v_i32m1(map + (ptrdiff_t)i * C + j, row_stride, vl);

            vbool32_t flag_nz = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
            vbool32_t map_nz = __riscv_vmsne_vx_i32m1_b32(vmap, 0, vl);
            vbool32_t mismatch = __riscv_vmxor_mm_b32(flag_nz, map_nz, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vdiff = __riscv_vmerge_vvm_i32m1(vzero, vones, mismatch, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdiff, vl);
        }
        for (; i < R; ++i) {
            tail_sum += ((flag[i] != 0) != (map[(ptrdiff_t)i * C + j] != 0));
        }

        size_t vlr = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlr);
        int curSum = (int)__riscv_vmv_x_s_i32m1_i32(vres) + tail_sum;

        int other = R - curSum;
        total += (curSum > other) ? curSum : other;
    }

    return total;
}
