/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0651
 * Dataset record id: teacher::codenet_04f749243609790a_simple_seed::grounded_direct_v1
 * sample_id: codenet_04f749243609790a_simple_seed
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
int simple_seed_popcount(const unsigned int *arr) {
    unsigned int a = arr[0];
    int ret = 0;
    while (a != 0u) {
        ret++;
        a = (a - 1u) & a;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_popcount(const unsigned int *arr)
{
    size_t vl = __riscv_vsetvl_e8m1(4);
    vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)arr, vl);

    vuint8m1_t t = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(v, 1, vl), 0x55, vl);
    v = __riscv_vsub_vv_u8m1(v, t, vl);

    vuint8m1_t lo = __riscv_vand_vx_u8m1(v, 0x33, vl);
    vuint8m1_t hi =
        __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(v, 2, vl), 0x33, vl);
    v = __riscv_vadd_vv_u8m1(lo, hi, vl);

    v = __riscv_vand_vx_u8m1(__riscv_vadd_vv_u8m1(v, __riscv_vsrl_vx_u8m1(v, 4, vl), vl), 0x0F, vl);

    vuint8m1_t acc = __riscv_vmv_v_x_u8m1(0, vl);
    vuint8m1_t sumv = __riscv_vredsum_vs_u8m1_u8m1(v, acc, vl);
    uint8_t out[1];
    __riscv_vse8_v_u8m1(out, sumv, 1);
    return (int)out[0];
}
