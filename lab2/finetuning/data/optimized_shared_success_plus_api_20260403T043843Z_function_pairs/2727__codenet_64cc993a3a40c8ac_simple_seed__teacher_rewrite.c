/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2727
 * Dataset record id: teacher::codenet_64cc993a3a40c8ac_simple_seed::grounded_direct_v1
 * sample_id: codenet_64cc993a3a40c8ac_simple_seed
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
int build_parity_combinations(const int *a, int *out) {
    int count = 0;
    for (int i = 0; i < 16; ++i) {
        int x = i >> 2;
        int y = i & 3;
        if ((x & 1) != (y & 1)) {
            out[count] = a[x] + a[y];
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_parity_combinations(const int *a, int *out)
{
    int32_t a0 = (int32_t)a[0];
    int32_t a1 = (int32_t)a[1];
    int32_t a2 = (int32_t)a[2];
    int32_t a3 = (int32_t)a[3];

    int32_t xvals[8] = {a0, a0, a1, a1, a2, a2, a3, a3};
    int32_t yvals[8] = {a1, a3, a0, a2, a1, a3, a0, a2};

    size_t vl = __riscv_vsetvl_e32m2((size_t)8);
    vint32m2_t vx = __riscv_vle32_v_i32m2(xvals, vl);
    vint32m2_t vy = __riscv_vle32_v_i32m2(yvals, vl);
    vint32m2_t vs = __riscv_vadd_vv_i32m2(vx, vy, vl);
    __riscv_vse32_v_i32m2((int32_t *)out, vs, vl);

    return 8;
}
