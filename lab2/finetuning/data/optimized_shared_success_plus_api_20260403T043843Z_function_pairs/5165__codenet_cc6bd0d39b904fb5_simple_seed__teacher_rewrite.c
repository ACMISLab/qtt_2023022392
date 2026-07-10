/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5165
 * Dataset record id: teacher::codenet_cc6bd0d39b904fb5_simple_seed::grounded_direct_v1
 * sample_id: codenet_cc6bd0d39b904fb5_simple_seed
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
int calc(int y, int m, int d, int *arr, int n) {
    int res = 0;
    int base = (y % 3 == 0) ? ((m - 1) * 20 + d) : ((m - 1) * 19 + d);
    for (int i = 0; i < n; ++i) {
        int v = arr[i] + base;
        arr[i] = v;
        res += v;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int y, int m, int d, int *arr, int n)
{
    int base = (y % 3 == 0) ? ((m - 1) * 20 + d) : ((m - 1) * 19 + d);

    if (n <= 0) {
        return 0;
    }

    int32_t *a32 = (int32_t *)arr;
    const int32_t base32 = (int32_t)base;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const int vl_i = (int)vlmax;
    const vuint32m1_t v_idu = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t v_acc = v_zero;

    int i = 0;
    int remaining = n;

    while (remaining >= vl_i) {
        vint32m1_t va = __riscv_vle32_v_i32m1(a32 + i, vlmax);
        vint32m1_t vv = __riscv_vadd_vx_i32m1(va, base32, vlmax);
        __riscv_vse32_v_i32m1(a32 + i, vv, vlmax);

        v_acc = __riscv_vadd_vv_i32m1(v_acc, vv, vlmax);

        i += vl_i;
        remaining -= vl_i;
    }

    if (remaining > 0) {
        vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(v_idu, (uint32_t)remaining, vlmax);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(m_tail, a32 + i, vlmax);
        va = __riscv_vmerge_vvm_i32m1(v_zero, va, m_tail, vlmax);

        vint32m1_t vv = __riscv_vadd_vx_i32m1(va, base32, vlmax);
        vv = __riscv_vmerge_vvm_i32m1(v_zero, vv, m_tail, vlmax);
        __riscv_vse32_v_i32m1_m(m_tail, a32 + i, vv, vlmax);

        v_acc = __riscv_vadd_vv_i32m1(v_acc, vv, vlmax);
    }

    const vint32m1_t v_zero1 = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_acc, v_zero1, vlmax);

    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, v_red, 1);
    return (int)sum;
}
