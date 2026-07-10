/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5053
 * Dataset record id: teacher::codenet_c5f1ca6d621d2098_simple_seed::grounded_direct_v1
 * sample_id: codenet_c5f1ca6d621d2098_simple_seed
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
int column_majority_sum(const int *A, int R, int C, int cur) {
    int sum = 0;
    if (cur == R) {
        for (int i = 0; i < C; i++) {
            int sum1 = 0, sum2 = 0;
            for (int j = 0; j < R; j++) {
                if (A[j * C + i] == 1) sum1++;
                else sum2++;
            }
            sum += (sum1 > sum2) ? sum1 : sum2;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *A, int R, int C, int cur)
{
    if (cur != R) return 0;
    if (R <= 0 || C <= 0) return 0;

    const size_t kCap = 16;
    size_t vl = __riscv_vsetvl_e32m1(kCap);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = vzero;
    vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);

    const int32_t *A32 = (const int32_t *)A;

    int col = 0;
    int vec_end = C - (C % (int)vl);
    for (; col < vec_end; col += (int)vl) {
        vint32m1_t vone_count = vzero;

        for (int j = 0; j < R; ++j) {
            const int32_t *rowp = A32 + (size_t)j * (size_t)C + (size_t)col;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vone_count = __riscv_vadd_vv_i32m1(vone_count, inc, vl);
        }

        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vone_count, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vone_count, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmaj, vl);
    }

    int tail_sum = 0;
    for (; col < C; ++col) {
        int sum1 = 0;
        for (int j = 0; j < R; ++j) {
            sum1 += (A[j * C + col] == 1);
        }
        int sum2 = R - sum1;
        tail_sum += (sum1 > sum2) ? sum1 : sum2;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);
    return sum + tail_sum;
}
