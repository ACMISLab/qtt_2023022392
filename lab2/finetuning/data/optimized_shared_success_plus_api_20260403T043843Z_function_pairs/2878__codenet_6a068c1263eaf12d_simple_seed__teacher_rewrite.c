/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2878
 * Dataset record id: teacher::codenet_6a068c1263eaf12d_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a068c1263eaf12d_simple_seed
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
int is_prime_from_array(const int *arr, int idx)
{
    int m = *(arr + idx);
    int k = 2;
    int is_prime = 1;
    while (k * k <= m) {
        is_prime = is_prime & (m % k != 0);
        k++;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_array(const int *arr, int idx)
{
    int m = *(arr + idx);
    if (m < 4) {
        return 1;
    }

    int limit = (int)__builtin_sqrt((double)m);
    while ((int64_t)(limit + 1) * (int64_t)(limit + 1) <= (int64_t)m) {
        ++limit;
    }
    while ((int64_t)limit * (int64_t)limit > (int64_t)m) {
        --limit;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(limit - 1));
    vuint32m1_t vhit_acc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int k = 2;
    while (k <= limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - k + 1));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        vuint32m1_t vm = __riscv_vmv_v_x_u32m1((uint32_t)m, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vm, vk, vl);

        vbool32_t mdiv = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        vuint32m1_t vhit = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0u, vl), 1u, mdiv, vl);
        vhit_acc = __riscv_vor_vv_u32m1(vhit_acc, vhit, vl);

        k += (int)vl;
    }

    vuint32m1_t vred =
        __riscv_vredsum_vs_u32m1_u32m1(vhit_acc, __riscv_vmv_v_x_u32m1(0u, (size_t)1), vlmax);
    uint32_t hits = 0;
    __riscv_vse32_v_u32m1(&hits, vred, (size_t)1);
    return hits ? 0 : 1;
}
