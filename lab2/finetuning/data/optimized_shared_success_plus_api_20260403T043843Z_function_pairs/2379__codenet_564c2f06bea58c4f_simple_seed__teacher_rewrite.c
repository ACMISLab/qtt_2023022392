/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2379
 * Dataset record id: teacher::codenet_564c2f06bea58c4f_simple_seed::grounded_direct_v1
 * sample_id: codenet_564c2f06bea58c4f_simple_seed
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
int sort_digits_and_compose(int *restrict num, int m) {
    int ret = 0;
    for (int i = 0; i < m - 1; ++i) {
        for (int j = m - 1; j > i; --j) {
            int a = num[j - 1];
            int b = num[j];
            int s = b < a;
            num[j - 1] = s ? b : a;
            num[j] = s ? a : b;
        }
    }
    int place = 1;
    for (int i = 0; i < m; ++i) {
        ret += num[i] * place;
        place *= 10;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sort_digits_and_compose(int *restrict num, int m)
{
    int ret = 0;
    for (int i = 0; i < m - 1; ++i) {
        for (int j = m - 1; j > i; --j) {
            int a = num[j - 1];
            int b = num[j];
            int s = b < a;
            num[j - 1] = s ? b : a;
            num[j] = s ? a : b;
        }
    }

    if (m <= 0) {
        return 0;
    }

    size_t requested_vl = (size_t)(m < 9 ? m : 9);
    size_t vl = __riscv_vsetvl_e32m1(requested_vl);
    if (vl == 0) {
        int place = 1;
        for (int i = 0; i < m; ++i) {
            ret += num[i] * place;
            place *= 10;
        }
        return ret;
    }

    int32_t base = 1;
    for (size_t i = 0; i < vl; ++i) {
        base *= 10;
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int32_t buf[9];
    int block_count = (m + (int)vl - 1) / (int)vl;
    for (int b = block_count - 1; b >= 0; --b) {
        for (size_t k = 0; k < vl; ++k) {
            buf[k] = 0;
        }
        int block_start = b * (int)vl;
        int remaining = m - block_start;
        int blk = remaining < (int)vl ? remaining : (int)vl;
        for (int k = 0; k < blk; ++k) {
            buf[k] = (int32_t)num[block_start + k];
        }

        vint32m1_t vdigits = __riscv_vle32_v_i32m1((const int32_t *)buf, vl);
        vacc = __riscv_vmul_vx_i32m1(vacc, base, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vdigits, vl);
    }

    static const int32_t pow10[9] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
    };
    const vint32m1_t vpow = __riscv_vle32_v_i32m1(pow10, vl);
    const vint32m1_t vweighted = __riscv_vmul_vv_i32m1(vacc, vpow, vl);
    const vint32m1_t vsum =
        __riscv_vredsum_vs_i32m1_i32m1(vweighted, __riscv_vmv_v_x_i32m1(0, vl), vl);
    ret = __riscv_vmv_x_s_i32m1_i32(vsum);

    return ret;
}
