/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4851
 * Dataset record id: teacher::codenet_bdfe6b25b7439006_simple_seed::grounded_direct_v1
 * sample_id: codenet_bdfe6b25b7439006_simple_seed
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
int is_prime(const int *nums) {
    int num = nums[0];
    if (num == 0 || num == 1) return 0;
    for (int i = 2; i * i < num + 1; ++i) {
        if (num % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime(const int *nums)
{
    int num = nums[0];
    if (num == 0 || num == 1) return 0;

    const int32_t idx_base[16] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    };

    int64_t limit = (int64_t)num + 1;

    for (int i = 2;;) {
        int avl = 16;
        for (int k = 0; k < 16; ++k) {
            int d = i + k;
            int64_t dd = (int64_t)d * (int64_t)d;
            if (dd >= limit) {
                avl = k;
                break;
            }
        }
        if (avl <= 0) break;

        size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
        vint32m1_t vidx = __riscv_vle32_v_i32m1(idx_base, vl);
        vint32m1_t vdiv = __riscv_vadd_vx_i32m1(vidx, (int32_t)i, vl);
        vint32m1_t vnum = __riscv_vmv_v_x_i32m1((int32_t)num, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vnum, vdiv, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        if (__riscv_vcpop_m_b32(mdiv, vl) != 0) return 0;

        i += (int)vl;
    }

    return 1;
}
