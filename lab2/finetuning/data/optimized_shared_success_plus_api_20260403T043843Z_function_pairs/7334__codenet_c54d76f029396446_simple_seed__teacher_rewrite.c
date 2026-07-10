/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7334
 * Dataset record id: teacher::codenet_c54d76f029396446_simple_seed::skeleton_first_v1
 * sample_id: codenet_c54d76f029396446_simple_seed
 * split: test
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
void countSum(const int *senbei, const int *rowFlag, int r, int c, int *Max) {
    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int mismatch = 0;
        for (int j = 0; j < r; ++j) {
            mismatch += ((senbei[j * c + i] ^ rowFlag[j]) & 1);
        }
        sum += (mismatch > (r - mismatch)) ? mismatch : (r - mismatch);
    }
    if (sum > *Max) {
        *Max = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void countSum(const int *senbei, const int *rowFlag, int r, int c, int *Max)
{
    int sum = 0;

    for (int i = 0; i < c; ) {
        size_t avl = (size_t)(c - i);
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t vmismatch = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *base = (const int32_t *)(senbei + (size_t)j * (size_t)c + (size_t)i);
            vint32m1_t vsen = __riscv_vle32_v_i32m1(base, vl);

            vint32m1_t vtmp = __riscv_vxor_vx_i32m1(vsen, rowFlag[j], vl);
            vint32m1_t vbit = __riscv_vand_vx_i32m1(vtmp, 1, vl);

            vmismatch = __riscv_vadd_vv_i32m1(vmismatch, vbit, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vmismatch, r, vl);
        vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vmismatch, vother, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmaxv, vzero, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(vred);

        i += (int)vl;
    }

    if (sum > *Max) {
        *Max = sum;
    }
}
