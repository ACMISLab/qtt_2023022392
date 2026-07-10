/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3993
 * Dataset record id: teacher::codenet_995de5770a5a12d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_995de5770a5a12d7_simple_seed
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
int mcxi_to_int_from_used(const int used[256]) {
    int sum = 0;
    for (int i = 0; i < 4; ++i) {
        int weight = (i == 0) ? 1000 : (i == 1) ? 100 : (i == 2) ? 10 : 1;
        sum += weight * used[(unsigned char)"mcxi"[i]];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi_to_int_from_used(const int used[256])
{
    const uint32_t idx_bytes_arr[4] = {
        (uint32_t)'m' * (uint32_t)sizeof(int32_t),
        (uint32_t)'c' * (uint32_t)sizeof(int32_t),
        (uint32_t)'x' * (uint32_t)sizeof(int32_t),
        (uint32_t)'i' * (uint32_t)sizeof(int32_t),
    };
    const int32_t weights_arr[4] = { 1000, 100, 10, 1 };

    size_t vl = __riscv_vsetvl_e32m1(4);
    vuint32m1_t idx_bytes = __riscv_vle32_v_u32m1(idx_bytes_arr, vl);
    vint32m1_t vused = __riscv_vloxei32_v_i32m1((const int32_t *)used, idx_bytes, vl);
    vint32m1_t vw = __riscv_vle32_v_i32m1(weights_arr, vl);
    vint32m1_t vprod = __riscv_vmul_vv_i32m1(vused, vw, vl);

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vprod, __riscv_vmv_v_x_i32m1(0, vl), vl);
    int32_t sum32;
    __riscv_vse32_v_i32m1(&sum32, red, 1);
    return (int)sum32;
}
