/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4045
 * Dataset record id: teacher::codenet_9bb6fe00504d3df8_simple_seed::grounded_direct_v1
 * sample_id: codenet_9bb6fe00504d3df8_simple_seed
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
int prime(const int *arr, int *flags, int n){
    int total = 0;
    for(int i = 0; i < n; ++i){
        int v = arr[i];
        int is_prime = (v > 1) && (v == 2 || (v % 2 != 0));
        flags[i] = is_prime;
        total += is_prime;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime(const int *arr, int *flags, int n)
{
    if (n <= 0) return 0;
    int total = 0;

    const char *arr_b = (const char *)arr;
    char *flags_b = (char *)flags;
    size_t bytes = (size_t)n * (size_t)sizeof(int);

    if (flags_b > arr_b && flags_b < arr_b + bytes) {
        for (int i = 0; i < n; ++i) {
            int v = arr[i];
            int is_prime = (v > 1) && (v == 2 || (v % 2 != 0));
            flags[i] = is_prime;
            total += is_prime;
        }
        return total;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    while (i < n) {
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vindex, (uint32_t)n, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(arr + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(va, 1, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(va, 2, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(va, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        vbool32_t m_prime = __riscv_vmand_mm_b32(m_gt1, __riscv_vmor_mm_b32(m_eq2, m_odd, vl), vl);
        vbool32_t m_active = __riscv_vmand_mm_b32(mask, m_prime, vl);

        vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, m_active, vl);
        __riscv_vse32_v_i32m1_m(mask, (int32_t *)(flags + i), vflag, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vflag, vl);
        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
