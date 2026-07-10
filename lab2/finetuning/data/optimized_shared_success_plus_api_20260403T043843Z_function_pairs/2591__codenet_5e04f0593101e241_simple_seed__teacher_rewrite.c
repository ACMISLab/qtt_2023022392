/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2591
 * Dataset record id: teacher::codenet_5e04f0593101e241_simple_seed::grounded_direct_v1
 * sample_id: codenet_5e04f0593101e241_simple_seed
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
int solve(const int *y, const int *m, const int *d, int *out, int n) {
    int ret = 0;
    for (int i = 0; i < n; ++i) {
        int Di = ((y[i] % 3) != 0 && (m[i] % 2) == 0) ? 19 : 20;
        int v = Di - d[i] + 1;
        out[i] = v;
        ret += v;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *y, const int *m, const int *d, int *out, int n) {
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    int step = (int)vlmax;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int i = 0;

    for (; i + step <= n; i += step) {
        size_t vl = vlmax;

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);

        vint32m1_t vnegd = __riscv_vmul_vx_i32m1(vd, (int32_t)-1, vl);
        vint32m1_t v = __riscv_vadd_vx_i32m1(vnegd, (int32_t)21, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vy, (int32_t)3, vl);
        vbool32_t y_not_div3 = __riscv_vmsne_vx_i32m1_b32(vrem3, 0, vl);

        vint32m1_t m_and1 = __riscv_vand_vx_i32m1(vm, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(m_and1, 0, vl);

        vbool32_t cond = __riscv_vmand_mm_b32(y_not_div3, m_even, vl);
        v = __riscv_vadd_vx_i32m1_m(cond, v, (int32_t)-1, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), v, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ret32 = 0;
    __riscv_vse32_v_i32m1(&ret32, vsum, (size_t)1);
    int ret = (int)ret32;

    for (; i < n; ++i) {
        int Di = ((y[i] % 3) != 0 && (m[i] % 2) == 0) ? 19 : 20;
        int v = Di - d[i] + 1;
        out[i] = v;
        ret += v;
    }

    return ret;
}
