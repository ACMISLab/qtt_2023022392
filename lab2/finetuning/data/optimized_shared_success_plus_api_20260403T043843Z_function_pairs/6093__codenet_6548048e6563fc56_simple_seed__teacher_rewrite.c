/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6093
 * Dataset record id: teacher::codenet_6548048e6563fc56_simple_seed::whitelist_strict_v1
 * sample_id: codenet_6548048e6563fc56_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int is_prime_at(const int *arr, int idx) {
    int x = arr[idx];
    if (x < 2) return 0;

    for (int i = 2; i * i <= x; ++i) {
        if (x % i == 0) return 0;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_at(const int *arr, int idx)
{
    int x = arr[idx];
    if (x < 2) return 0;
    if (x == 2) return 1;
    if ((x & 1) == 0) return 0;

    int i = 3;
    while ((int64_t)i * (int64_t)i <= (int64_t)x) {
        size_t vl_hw = __riscv_vsetvl_e32m1((size_t)64);
        int block = (int)vl_hw;

        int last_i = i + 2 * (block - 1);
        while (block > 0 && (int64_t)last_i * (int64_t)last_i > (int64_t)x) {
            --block;
            last_i -= 2;
        }
        if (block <= 0) break;

        size_t vl = __riscv_vsetvl_e32m1((size_t)block);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vmul_vx_u32m1(vid, 2u, vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vstep, (uint32_t)i, vl);

        vuint32m1_t vnum = __riscv_vmv_v_x_u32m1((uint32_t)x, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vnum, vdiv, vl);
        vbool32_t mz = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
        if (__riscv_vcpop_m_b32(mz, vl) != 0) return 0;

        i += 2 * block;
    }

    return 1;
}
