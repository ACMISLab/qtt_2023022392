/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1337
 * Dataset record id: teacher::codenet_2fc347d34961dc2b_simple_seed::grounded_direct_v1
 * sample_id: codenet_2fc347d34961dc2b_simple_seed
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
int simple_seed(const int *a, _Bool *flag)
{
    int count = 0;
    for (int i = 0; i < 31; ++i) {
        flag[i] = 0;
    }
    for (int i = 0; i < 28; ++i) {
        flag[i] = (a[i] < a[i + 3]);
        count += flag[i];
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *a, _Bool *flag)
{
    uint8_t *flag8 = (uint8_t *)flag;

    int i = 0;
    while (i < 31) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(31 - i));
        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(flag8 + i, v0, vl);
        i += (int)vl;
    }

    const int32_t *a32 = (const int32_t *)a;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)28);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    i = 0;
    while (i < 28) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(28 - i));

        vint32m1_t v0 = __riscv_vle32_v_i32m1(a32 + i, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(a32 + i + 3, vl);
        vbool32_t m = __riscv_vmslt_vv_i32m1_b32(v0, v3, vl);

        vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_flag32 = __riscv_vmerge_vvm_i32m1(v_zero, v_one, m, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, v_flag32, vl);

        vint16mf2_t v16 = __riscv_vnsra_wx_i16mf2(v_flag32, 0, vl);
        vint8mf4_t v8 = __riscv_vnsra_wx_i8mf4(v16, 0, vl);
        __riscv_vse8_v_i8mf4((int8_t *)(flag8 + i), v8, vl);

        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t count = 0;
    __riscv_vse32_v_i32m1(&count, vred, (size_t)1);
    return (int)count;
}
