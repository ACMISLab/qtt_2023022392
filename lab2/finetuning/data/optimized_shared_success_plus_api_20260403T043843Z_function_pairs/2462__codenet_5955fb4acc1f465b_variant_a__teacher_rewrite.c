/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2462
 * Dataset record id: teacher::codenet_5955fb4acc1f465b_variant_a::grounded_direct_v1
 * sample_id: codenet_5955fb4acc1f465b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int fenwick_prefix_sum(const int *bit, int i) {
    int ret = 0;
    while (i > 0) {
        ret += bit[i];
        i -= i & -i;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fenwick_prefix_sum(const int *bit, int i)
{
    if (i <= 0) {
        return 0;
    }

    int gathered[32];
    int count = 0;
    while (i > 0) {
        gathered[count++] = bit[i];
        i -= i & -i;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int offset = 0;
    while (offset < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - offset));
        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(gathered + offset), vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vv, vl);
        offset += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t lane0 = 0;
    __riscv_vse32_v_i32m1(&lane0, vred, 1);
    return (int)lane0;
}
