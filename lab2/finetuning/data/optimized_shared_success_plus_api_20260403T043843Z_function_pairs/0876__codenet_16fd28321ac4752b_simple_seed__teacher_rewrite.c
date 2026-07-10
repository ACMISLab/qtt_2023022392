/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0876
 * Dataset record id: teacher::codenet_16fd28321ac4752b_simple_seed::grounded_direct_v1
 * sample_id: codenet_16fd28321ac4752b_simple_seed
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
int is_prime_from_array(const int *arr, int idx) {
    int a = arr[idx];
    int flag = 1;
    if (a < 2) {
        return 0;
    }
    for (int i = 2; i <= a / i && flag == 1; ++i) {
        if (a % i == 0 && a != i) {
            flag = 0;
        }
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *arr, int idx)
{
    int a = arr[idx];
    if (a < 2) {
        return 0;
    }

    int limit = (int)__builtin_sqrt((double)a);
    while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)a) {
        limit++;
    }
    while ((long long)limit * (long long)limit > (long long)a) {
        limit--;
    }
    if (limit < 2) {
        return 1;
    }

    int i = 2;
    size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - 1));

    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vuint32m1_t va = __riscv_vmv_v_x_u32m1((uint32_t)a, vl);
    const vuint32m1_t vzeros = __riscv_vmv_v_x_u32m1(0, vl);
    const vuint32m1_t vones = __riscv_vmv_v_x_u32m1(1, vl);

    vuint32m1_t vfound = vzeros;
    for (; i + (int)vl - 1 <= limit; i += (int)vl) {
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(va, vdiv, vl);

        vbool32_t div_mask = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        vuint32m1_t vmatch = __riscv_vmerge_vvm_u32m1(vzeros, vones, div_mask, vl);
        vfound = __riscv_vor_vv_u32m1(vfound, vmatch, vl);
    }

    vuint32m1_t vred = __riscv_vredor_vs_u32m1_u32m1(vfound, vzeros, vl);
    if (__riscv_vmv_x_s_u32m1_u32(vred) != 0) {
        return 0;
    }

    for (; i <= limit; ++i) {
        if ((a % i) == 0 && a != i) {
            return 0;
        }
    }
    return 1;
}
