/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6164
 * Dataset record id: teacher::codenet_980d712da9e3dbdf_simple_seed::whitelist_strict_v1
 * sample_id: codenet_980d712da9e3dbdf_simple_seed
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
void Convert(int num, int out[4]) {
    for (int i = 0; i < 4; ++i) {
        int t = num % 10;
        out[i] = t;
        num /= 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Convert(int num, int out[4])
{
    const size_t vl = __riscv_vsetvl_e32m1(4);

    const int32_t divs[4] = {1, 10, 100, 1000};
    const vint32m1_t vnum = __riscv_vmv_v_x_i32m1(num, vl);
    const vint32m1_t vdiv = __riscv_vle32_v_i32m1(divs, vl);

    const vint32m1_t vq = __riscv_vdiv_vv_i32m1(vnum, vdiv, vl);
    const vint32m1_t vdig = __riscv_vrem_vx_i32m1(vq, 10, vl);

    __riscv_vse32_v_i32m1((int32_t *)out, vdig, vl);
}
