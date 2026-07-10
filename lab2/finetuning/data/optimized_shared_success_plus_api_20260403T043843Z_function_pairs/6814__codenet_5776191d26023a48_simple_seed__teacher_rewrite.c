/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6814
 * Dataset record id: teacher::codenet_5776191d26023a48_simple_seed::grounded_direct_v1
 * sample_id: codenet_5776191d26023a48_simple_seed
 * split: val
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
void update_res_simple(int *res, int M, int Y) {
    int add = (Y % 3 == 0) ? 20 : 19;
    for (int mm = M + 1; mm <= 10; ++mm) {
        res[mm] = res[mm] + add;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_res_simple(int *res, int M, int Y)
{
    int add = (Y % 3 == 0) ? 20 : 19;

    int start = M + 1;
    int count = 10 - M;
    if (count <= 0) return;

    size_t remaining = (size_t)count;
    int32_t *p = (int32_t *)(res + start);
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        v = __riscv_vadd_vx_i32m1(v, (int32_t)add, vl);
        __riscv_vse32_v_i32m1(p, v, vl);
        p += vl;
        remaining -= vl;
    }
}
