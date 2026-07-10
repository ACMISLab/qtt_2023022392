/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4691
 * Dataset record id: teacher::codenet_b5df5540eeafec55_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5df5540eeafec55_simple_seed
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
void tenToM(int num, int digits[4]) {
    for (int i = 0; i < 4; ++i) {
        digits[i] = num % 10;
        num /= 10;
    }
    for (int i = 3, j = 0; j < i; --i, ++j) {
        int t = digits[j];
        digits[j] = digits[i];
        digits[i] = t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tenToM(int num, int digits[4])
{
    int32_t n = (int32_t)num;
    int32_t qn = n / 10000;
    int32_t q0 = n / 1000;
    int32_t q1 = n / 100;
    int32_t q2 = n / 10;

    int32_t q[4] = {q0, q1, q2, n};
    int32_t next[4] = {qn, q0, q1, q2};

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vq = __riscv_vle32_v_i32m1(q, vl);
    vint32m1_t vnxt = __riscv_vle32_v_i32m1(next, vl);
    vint32m1_t vsub = __riscv_vmul_vx_i32m1(vnxt, (int32_t)-10, vl);
    vint32m1_t vdig = __riscv_vadd_vv_i32m1(vq, vsub, vl);
    __riscv_vse32_v_i32m1((int32_t *)digits, vdig, vl);
}
