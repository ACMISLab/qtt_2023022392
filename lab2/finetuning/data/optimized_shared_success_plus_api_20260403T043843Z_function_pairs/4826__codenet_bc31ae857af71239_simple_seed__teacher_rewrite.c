/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4826
 * Dataset record id: teacher::codenet_bc31ae857af71239_simple_seed::grounded_direct_v1
 * sample_id: codenet_bc31ae857af71239_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int ans(int o, int n, int m, const int *a, const int *b){
    int re = 0;
    int col;
    if (o != n) {
        return 0;
    }
    for (col = 0; col < m; col++) {
        int row;
        int ones = 0;
        for (row = 0; row < n; row++) {
            ones += (a[row * m + col] + b[row]) & 1;
        }
        re += (ones * 2 > n) ? (n - ones) : ones;
    }
    return re;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ans(int o, int n, int m, const int *a, const int *b)
{
    int re = 0;
    if (o != n) {
        return 0;
    }

    for (int col = 0; col < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - col));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < n; row++) {
            const int32_t *pa = (const int32_t *)(a + (size_t)row * (size_t)m + (size_t)col);
            vint32m1_t va = __riscv_vle32_v_i32m1(pa, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(va, (int32_t)b[row], vl);
            vint32m1_t vbit = __riscv_vand_vx_i32m1(vsum, 1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vbit, vl);
        }

        int32_t half = (int32_t)((unsigned int)n >> 1);
        vbool32_t gt_half = __riscv_vmsgt_vx_i32m1_b32(vacc, half, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1((int32_t)n, vl);
        vint32m1_t vflip = __riscv_vsub_vv_i32m1(vn, vacc, vl);
        vint32m1_t vcost = __riscv_vmerge_vvm_i32m1(vacc, vflip, gt_half, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcost, vzero, vl);
        int32_t chunk_sum = 0;
        __riscv_vse32_v_i32m1(&chunk_sum, vred, 1);
        re += (int)chunk_sum;

        col += (int)vl;
    }

    return re;
}
