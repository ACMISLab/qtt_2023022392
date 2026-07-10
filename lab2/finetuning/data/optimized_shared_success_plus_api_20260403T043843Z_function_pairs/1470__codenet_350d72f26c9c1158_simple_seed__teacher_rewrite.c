/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1470
 * Dataset record id: teacher::codenet_350d72f26c9c1158_simple_seed::grounded_direct_v1
 * sample_id: codenet_350d72f26c9c1158_simple_seed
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
int power10(int n){
    int a = 1;
    int *p = &a;
    for (int i = 0; i < n; ++i) {
        p[0] *= 10;
    }
    return p[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int power10(int n)
{
    if (n <= 0) {
        return 1;
    }

    if (n <= 9) {
        const int32_t pow10_tab[10] = {
            1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000};
        size_t vl = __riscv_vsetvl_e32m8(10);
        vint32m8_t vtab = __riscv_vle32_v_i32m8(pow10_tab, vl);
        vuint32m8_t vidx = __riscv_vmv_v_x_u32m8((uint32_t)n, vl);
        vint32m8_t vout = __riscv_vrgather_vv_i32m8(vtab, vidx, vl);
        return (int)__riscv_vmv_x_s_i32m8_i32(vout);
    }

    int a = 1;
    for (int i = 0; i < n; ++i) {
        a *= 10;
    }
    return a;
}
