/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0934
 * Dataset record id: teacher::codenet_1c95b9ff3a91e710_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c95b9ff3a91e710_simple_seed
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
int codenet_simple_seed_v2(int b, int m, int *restrict num) {
    int ret = 0;
    int tmp = 1;
    for (int i = 1; i < m; ++i) {
        tmp *= 10;
    }
    for (int i = m - 1; i >= 0; --i) {
        num[i] = b / tmp;
        b %= tmp;
        tmp = (tmp > 1) ? (tmp / 10) : 1;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_v2(int b, int m, int *restrict num)
{
    int ret = 0;
    if (m <= 0) return ret;

    int32_t pow10[m];
    int32_t p = 1;
    for (int i = 0; i < m; ++i) {
        pow10[i] = p;
        if (i + 1 < m) p *= 10;
    }

    int i = 0;
    const int limit = m - 1;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + i), vl);
        vint32m1_t vb = __riscv_vmv_v_x_i32m1((int32_t)b, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vb, vpow, vl);
        vint32m1_t vdig = __riscv_vrem_vx_i32m1(vq, (int32_t)10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(num + i), vdig, vl);
        i += (int)vl;
    }

    num[m - 1] = b / (int)pow10[m - 1];
    return ret;
}
