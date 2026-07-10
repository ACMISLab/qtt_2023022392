/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5707
 * Dataset record id: teacher::codenet_e92866dd32c3e173_simple_seed::grounded_direct_v1
 * sample_id: codenet_e92866dd32c3e173_simple_seed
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
int count_three_or_odd(const int *arr, int n) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        cnt += (v == 3) || ((v & 1) != 0);
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_three_or_odd(const int *arr, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    int vec_n = n - (n % (int)vl);
    for (; i < vec_n; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(v, 3, vl);
        vint32m1_t v1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);

        vbool32_t m = __riscv_vmor_mm_b32(m_eq3, m_odd, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int cnt = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < n; ++i) {
        int v = arr[i];
        cnt += (v == 3) || ((v & 1) != 0);
    }

    return cnt;
}
