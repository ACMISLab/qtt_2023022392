/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4820
 * Dataset record id: teacher::codenet_bbc53ba37094b208_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbc53ba37094b208_simple_seed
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
int year(const int *arr, int n){
    int res = 0;
    for (int i = n + 1; i < 1000; ++i) {
        res += (arr[i] % 3) != 0;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int year(const int *arr, int n)
{
    int i = n + 1;
    if (i >= 1000) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vid, (uint32_t)sizeof(int32_t), vlmax);
    vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    while (i < 1000) {
        int32_t remaining = 1000 - i;
        int32_t limit = remaining - 1;
        vbool32_t m_active = __riscv_vmsle_vx_i32m1_b32(vid_i, limit, vlmax);

        vint32m1_t va =
            __riscv_vluxei32_v_i32m1_m(m_active, (const int32_t *)(arr + i), vidx, vlmax);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(va, 3, vlmax);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vlmax);
        vbool32_t m_count = __riscv_vmand_mm_b32(m_active, m_nz, vlmax);
        vint32m1_t vadd = __riscv_vmerge_vxm_i32m1(vzero, 1, m_count, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vlmax);

        i += (int)vlmax;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vsum, vl1);
    return (int)out;
}
