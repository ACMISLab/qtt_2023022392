/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5742
 * Dataset record id: teacher::codenet_ec36d16f196629e4_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec36d16f196629e4_simple_seed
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
int count_from_d(const int *arr, int D) {
    int res = 0;
    int upper = arr[0] ? 20 : 19;
    for (int dd = D; dd <= upper; ++dd) {
        res += arr[dd] >= 0;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_from_d(const int *arr, int D)
{
    int upper = arr[0] ? 20 : 19;
    if (D > upper) {
        return 0;
    }

    const int32_t *p = (const int32_t *)arr + D;
    const int n = upper - D + 1;

    const size_t vl = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    int i = 0;
    while (i < n) {
        const uint32_t rem = (uint32_t)(n - i);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);
        const vint32m1_t v = __riscv_vle32_v_i32m1_m(m, p + i, vl);
        const vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
        const vint32m1_t vinc_active = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        const vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vinc_active, m_ge0, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
        i += (int)vl;
    }

    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
