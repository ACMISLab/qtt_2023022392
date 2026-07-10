/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3676
 * Dataset record id: teacher::codenet_8cd8ded92796e3f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_8cd8ded92796e3f8_simple_seed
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
int check(const int *arr, int n){
    int i = 0;
    int count = 0;
    while(i < n){
        count += (arr[i] > 0);
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const int *arr, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mpos, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
    }

    int remaining = n - i;
    if (remaining) {
        const int32_t *tail_base = (const int32_t *)(arr + (n - (int)vl));
        vint32m1_t v = __riscv_vle32_v_i32m1(tail_base, vl);

        uint32_t thresh = (uint32_t)(vl - (size_t)remaining);
        vbool32_t m_ign = __riscv_vmsltu_vx_u32m1_b32(vid, thresh, vl);
        v = __riscv_vmerge_vxm_i32m1(v, 0, m_ign, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mpos, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vred, 1);
    return (int)out;
}
