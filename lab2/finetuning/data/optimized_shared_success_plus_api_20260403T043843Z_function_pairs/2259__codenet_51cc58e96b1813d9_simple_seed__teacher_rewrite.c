/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2259
 * Dataset record id: teacher::codenet_51cc58e96b1813d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_51cc58e96b1813d9_simple_seed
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
int check_and_insert_train(int traintemp, int *restrict train, int cnt) {
    int flag = 1;
    for (int i = 0; i < cnt; ++i) {
        flag = (train[i] == traintemp) ? 0 : flag;
    }
    if (flag) {
        train[cnt] = traintemp;
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_and_insert_train(int traintemp, int *restrict train, int cnt)
{
    int found = 0;

    if (cnt > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
        vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vlmax);

        size_t i = 0;
        while (i < (size_t)cnt) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cnt - i);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(train + i), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)traintemp, vl);

            vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t ones = __riscv_vmerge_vxm_u32m1(z, 1u, m, vl);
            acc = __riscv_vor_vv_u32m1_tu(acc, acc, ones, vl);
            i += vl;
        }

        vbool32_t any = __riscv_vmsne_vx_u32m1_b32(acc, 0, vlmax);
        found = (__riscv_vcpop_m_b32(any, vlmax) != 0);
    }

    int flag = found ? 0 : 1;
    if (flag) {
        train[cnt] = traintemp;
    }
    return flag;
}
