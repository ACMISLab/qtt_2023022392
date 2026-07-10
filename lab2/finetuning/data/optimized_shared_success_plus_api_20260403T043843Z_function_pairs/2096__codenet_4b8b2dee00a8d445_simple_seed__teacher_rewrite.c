/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2096
 * Dataset record id: teacher::codenet_4b8b2dee00a8d445_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b8b2dee00a8d445_simple_seed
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
void exc2inc_simple_seed(const int *src, int *dst, int n, int p) {
    int i = 0;
    int denom = 100 + p;
    while (i < n) {
        int y = src[i];
        int base = y * 100;
        int tmp = base / denom;
        int inc = ((tmp + 1) * denom <= base);
        dst[i] = tmp + inc;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void exc2inc_simple_seed(const int *src, int *dst, int n, int p)
{
    if (n <= 0) return;

    int i = 0;
    int denom = 100 + p;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
        vint32m1_t vbase = __riscv_vmul_vx_i32m1(vy, 100, vl);
        vint32m1_t vtmp = __riscv_vdiv_vx_i32m1(vbase, denom, vl);

        vint32m1_t vtmp1 = __riscv_vadd_vx_i32m1(vtmp, 1, vl);
        vint32m1_t vmul = __riscv_vmul_vx_i32m1(vtmp1, denom, vl);
        vbool32_t minc = __riscv_vmsle_vv_i32m1_b32(vmul, vbase, vl);

        vint32m1_t vout = __riscv_vadd_vx_i32m1_m(minc, vtmp, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);

        i += (int)vl;
    }
}
